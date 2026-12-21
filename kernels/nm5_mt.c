// Thread pool + multi-threaded drivers around the assembly kernels (role B C glue).
// Kept small and portable: pthreads + C11 atomics only.
#include <math.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include "nm5_kernels.h"

// ---------------- pool ----------------
// Workers spin briefly on a generation counter, then block on a condvar. Work is handed out in
// `grain`-sized chunks from one atomic counter (dynamic: Super and Performance cores differ in speed).
#define MAXTH 64
static struct {
    int n;                       // total threads incl. caller
    pthread_t th[MAXTH];
    _Atomic uint64_t gen;
    _Atomic size_t next;
    _Atomic int done;
    nm5_task_fn fn; void *ctx; size_t total, grain;
    pthread_mutex_t m; pthread_cond_t c;
} P = {.m = PTHREAD_MUTEX_INITIALIZER, .c = PTHREAD_COND_INITIALIZER};

static void run_chunks(int tid) {
    for (;;) {
        size_t i0 = atomic_fetch_add_explicit(&P.next, P.grain, memory_order_relaxed);
        if (i0 >= P.total) break;
        size_t i1 = i0 + P.grain < P.total ? i0 + P.grain : P.total;
        P.fn(P.ctx, i0, i1, tid);
    }
}
static void *worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t seen = 0;
    for (;;) {
        uint64_t g; int spins = 0;
        while ((g = atomic_load_explicit(&P.gen, memory_order_acquire)) == seen) {
            if (++spins < 200000) { __asm__ volatile("yield"); continue; }
            pthread_mutex_lock(&P.m);
            while (atomic_load(&P.gen) == seen) pthread_cond_wait(&P.c, &P.m);
            pthread_mutex_unlock(&P.m);
        }
        seen = g;
        if (tid >= P.n) continue;                      // pool shrunk: idle
        run_chunks(tid);
        atomic_fetch_add_explicit(&P.done, 1, memory_order_release);
    }
    return 0;
}
static int P_spawned = 1;
void nm5_pool_init(int nth) {
    if (nth < 1) nth = 1;
    if (nth > MAXTH) nth = MAXTH;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    while (P_spawned < nth) { pthread_create(&P.th[P_spawned], 0, worker, (void *)(intptr_t)P_spawned); P_spawned++; }
    P.n = nth;
}
int nm5_pool_size(void) { return P.n ? P.n : 1; }
void nm5_parallel_for(nm5_task_fn fn, void *ctx, size_t n, size_t grain) {
    if (!P.n) nm5_pool_init(1);
    if (grain == 0) grain = 1;
    if (P.n == 1 || n <= grain) { fn(ctx, 0, n, 0); return; }
    P.fn = fn; P.ctx = ctx; P.total = n; P.grain = grain;
    atomic_store_explicit(&P.next, 0, memory_order_relaxed);
    atomic_store_explicit(&P.done, 0, memory_order_relaxed);
    pthread_mutex_lock(&P.m);
    atomic_fetch_add_explicit(&P.gen, 1, memory_order_release);
    pthread_cond_broadcast(&P.c);
    pthread_mutex_unlock(&P.m);
    run_chunks(0);
    // workers with tid >= P.n do not count
    int want = P.n - 1;
    while (atomic_load_explicit(&P.done, memory_order_acquire) < want) __asm__ volatile("yield");
}
static size_t auto_grain(size_t n) { size_t g = n / ((size_t)nm5_pool_size() * 6); return g ? g : 1; }

// ---------------- scratch ----------------
static void *grow(void **p, size_t *cap, size_t need) {
    if (need > *cap) { free(*p); *p = aligned_alloc(64, (need + 63) & ~(size_t)63); *cap = need; }
    return *p;
}

// ---------------- GEMV ----------------
typedef struct { const uint8_t *W; const int8_t *xq; const float *xs; float g; float *y; size_t K; int acc; } gv4_t;
static void gv4_task(void *c, size_t i0, size_t i1, int tid) {
    (void)tid; gv4_t *a = c; size_t per = a->K / 64 * 576;
    nm5_gemv_nvfp4_t16(a->W + i0 * per, a->xq, a->xs, a->g, a->y + 16 * i0, i1 - i0, a->K, a->acc);
}
void nm5_mt_gemv_nvfp4(const uint8_t *W, const float *x, float g, float *y, size_t N, size_t K) {
    static void *bq, *bs; static size_t cq, cs;
    int8_t *xq = grow(&bq, &cq, K); float *xs = grow(&bs, &cs, K / 64 * 4);
    nm5_quant_act_q8(x, xq, xs, K);
    gv4_t a = {W, xq, xs, g, y, K, 0};
    nm5_parallel_for(gv4_task, &a, N / 16, auto_grain(N / 16));
}

typedef struct { const uint8_t *W; const uint16_t *xh; float s; float *y; size_t K; } gv8_t;
static void gv8_task(void *c, size_t i0, size_t i1, int tid) {
    (void)tid; gv8_t *a = c;
    nm5_gemv_fp8(a->W + 4 * i0 * a->K, a->xh, a->s, a->y + 4 * i0, 4 * (i1 - i0), a->K, 0);
}
void nm5_mt_gemv_fp8(const uint8_t *W, const float *x, float s, float *y, size_t N, size_t K) {
    static void *bh; static size_t ch;
    uint16_t *xh = grow(&bh, &ch, K * 2);
    nm5_f32_to_f16(x, xh, K);
    gv8_t a = {W, xh, s, y, K};
    nm5_parallel_for(gv8_task, &a, N / 4, auto_grain(N / 4));
}

// ---------------- MoE (fused expert gather) ----------------
// Phase 1: one parallel_for over (expert, 16-row tile) of all routed up_proj -> h_j (fp32).
// Phase 2: relu2 + q8 quantise each h_j. Phase 3: one parallel_for over 16-row output tiles;
// each task walks all experts' down_proj tile in order, accumulating w_j*gd_j*W_j h_j into y
// (asm acc mode) -> no reduction, no atomics, y written once per tile.
typedef struct {
    int topk; const uint8_t *const *up; const float *gu; const uint8_t *const *dn; const float *gd; const float *w;
    const int8_t *xq; const float *xs; float *h; int8_t *hq; float *hs; float *y; size_t L, I;
} moe_t;
static void moe_up(void *c, size_t i0, size_t i1, int tid) {
    (void)tid; moe_t *a = c; size_t tiles = a->I / 16, per = a->L / 64 * 576;
    while (i0 < i1) {
        size_t j = i0 / tiles, t = i0 % tiles, n = tiles - t;
        if (n > i1 - i0) n = i1 - i0;
        nm5_gemv_nvfp4_t16(a->up[j] + t * per, a->xq, a->xs, a->gu[j], a->h + j * a->I + 16 * t, n, a->L, 0);
        i0 += n;
    }
}
static void moe_act(void *c, size_t i0, size_t i1, int tid) {
    (void)tid; moe_t *a = c;
    for (size_t j = i0; j < i1; j++) {
        float *h = a->h + j * a->I;
        nm5_relu2_f32(h, h, a->I);
        nm5_quant_act_q8(h, a->hq + j * a->I, a->hs + j * (a->I / 64), a->I);
    }
}
static void moe_down(void *c, size_t i0, size_t i1, int tid) {
    (void)tid; moe_t *a = c; size_t per = a->I / 64 * 576;
    for (int j = 0; j < a->topk; j++)
        nm5_gemv_nvfp4_t16(a->dn[j] + i0 * per, a->hq + j * a->I, a->hs + j * (a->I / 64), a->w[j] * a->gd[j],
                           a->y + 16 * i0, i1 - i0, a->I, j > 0);
}
void nm5_mt_moe_nvfp4(int topk, const uint8_t *const *up, const float *gu, const uint8_t *const *dn, const float *gd,
                      const float *w, const float *x, float *y, size_t L, size_t I) {
    static void *b0, *b1, *b2, *b3, *b4; static size_t c0, c1, c2, c3, c4;
    moe_t a = {topk, up, gu, dn, gd, w, grow(&b0, &c0, L), grow(&b1, &c1, L / 64 * 4),
               grow(&b2, &c2, (size_t)topk * I * 4), grow(&b3, &c3, (size_t)topk * I), grow(&b4, &c4, (size_t)topk * I / 64 * 4), y, L, I};
    nm5_quant_act_q8(x, (int8_t *)a.xq, (float *)a.xs, L);
    size_t n1 = (size_t)topk * (I / 16);
    nm5_parallel_for(moe_up, &a, n1, auto_grain(n1));
    nm5_parallel_for(moe_act, &a, topk, 1);
    nm5_parallel_for(moe_down, &a, L / 16, auto_grain(L / 16));
}

// ---------------- prefill GEMM on SME (ZA outer products) ----------------
// C[M,N] = A[M,K] . B[N,K]^T, row-major fp32 in/out, M,N % 32 == 0, K % 2 == 0.
// Pack to 32-wide k-major panels, then one 32x32 ZA microkernel per output block.
typedef struct { const float *A, *B; float *C; void *Ap, *Bp; size_t M, N, K, ldc; int bf; } gm_t;
static void pack_f32(const float *X, size_t K, float *P) {      // 32 rows of X -> P[k*32+i]
    for (size_t i = 0; i < 32; i++) for (size_t k = 0; k < K; k++) P[k * 32 + i] = X[i * K + k];
}
static inline uint16_t bf16r(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
static void pack_bf16(const float *X, size_t K, uint16_t *P) { // P[(k/2)*64 + i*2 + (k&1)]
    for (size_t i = 0; i < 32; i++) for (size_t k = 0; k < K; k++) P[(k >> 1) * 64 + i * 2 + (k & 1)] = bf16r(X[i * K + k]);
}
static void gm_pack(void *c, size_t i0, size_t i1, int tid) {
    (void)tid; gm_t *a = c; size_t ma = a->M / 32, el = a->bf ? 2 : 4;
    for (size_t p = i0; p < i1; p++) {
        int isA = p < ma; size_t q = isA ? p : p - ma;
        const float *X = (isA ? a->A : a->B) + q * 32 * a->K;
        void *dst = (char *)(isA ? a->Ap : a->Bp) + q * 32 * a->K * el;
        if (a->bf) pack_bf16(X, a->K, dst); else pack_f32(X, a->K, dst);
    }
}
static void gm_run(void *c, size_t i0, size_t i1, int tid) {
    (void)tid; gm_t *a = c; size_t nb = a->N / 32, el = a->bf ? 2 : 4;
    for (size_t b = i0; b < i1; b++) {
        size_t mb = b / nb, n = b % nb;
        const void *ap = (char *)a->Ap + mb * 32 * a->K * el, *bp = (char *)a->Bp + n * 32 * a->K * el;
        float *C = a->C + mb * 32 * a->ldc + n * 32;
        if (a->bf) nm5_bfgemm_sme_32x32(ap, bp, C, a->K, a->ldc); else nm5_sgemm_sme_32x32(ap, bp, C, a->K, a->ldc);
    }
}
void nm5_mt_gemm_f32(const float *A, const float *B, float *C, size_t M, size_t N, size_t K, int bf) {
    static void *ba, *bb; static size_t ca, cb; size_t el = bf ? 2 : 4;
    gm_t a = {A, B, C, grow(&ba, &ca, M * K * el), grow(&bb, &cb, N * K * el), M, N, K, N, bf};
    nm5_parallel_for(gm_pack, &a, M / 32 + N / 32, 1);
    // n-major within a row of blocks: consecutive tasks share the A panel
    nm5_parallel_for(gm_run, &a, (M / 32) * (N / 32), auto_grain((M / 32) * (N / 32)));
}

// NVFP4 weights: dequantise each 32-column weight panel (2 tiles) once to bf16 (exact: e2m1*e4m3
// fits bf16's 8-bit significand), reuse across all M/32 row blocks, fold gscale at the end.
static const float FP4[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
static float e4m3f(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6);
    return (b & 0x80) ? -v : v;
}
void nm5_dequant_nvfp4_panel_bf16(const uint8_t *W2, size_t K, uint16_t *P) {
    size_t nc = K / 64;
    for (int t = 0; t < 2; t++)
        for (size_t c = 0; c < nc; c++) {
            const uint8_t *ch = W2 + (t * nc + c) * 576;
            for (int r = 0; r < 16; r++)
                for (int g = 0; g < 4; g++) {
                    float s = e4m3f(ch[512 + r * 4 + g]);
                    uint32_t tab[16];
                    for (int n = 0; n < 16; n++) { float v = FP4[n] * s; uint32_t u; memcpy(&u, &v, 4); tab[n] = u >> 16; }
                    for (int i = 0; i < 8; i++) {
                        uint8_t b = ch[r * 32 + g * 8 + i];
                        size_t kp = c * 32 + g * 8 + i;           // k/2
                        uint32_t v = tab[b & 15] | tab[b >> 4] << 16;
                        memcpy(&P[kp * 64 + (16 * t + r) * 2], &v, 4);
                    }
                }
        }
}
typedef struct { const uint8_t *W; const uint16_t *Ap; float g; float *C; size_t M, K, ldc; } gq_t;
static void gq_run(void *c, size_t i0, size_t i1, int tid) {
    gq_t *a = c; static void *bp[MAXTH]; static size_t cp[MAXTH];
    uint16_t *Bp = grow(&bp[tid], &cp[tid], a->K * 64);
    size_t per = a->K / 64 * 576;
    for (size_t n = i0; n < i1; n++) {
        nm5_dequant_nvfp4_panel_bf16(a->W + 2 * n * per, a->K, Bp);
        for (size_t mb = 0; mb < a->M / 32; mb++) {
            float *C = a->C + mb * 32 * a->ldc + n * 32;
            nm5_bfgemm_sme_32x32(a->Ap + mb * 32 * a->K, Bp, C, a->K, a->ldc);
            for (int i = 0; i < 32; i++) nm5_scale_f32(C + i * a->ldc, a->g, 32);
        }
    }
}
void nm5_mt_gemm_nvfp4(const uint8_t *W, const float *A, float g, float *C, size_t M, size_t N, size_t K, size_t ldc) {
    static void *ba; static size_t ca;
    gm_t pk = {A, 0, 0, grow(&ba, &ca, M * K * 2), 0, M, 0, K, 0, 1};
    nm5_parallel_for(gm_pack, &pk, M / 32, 1);
    gq_t a = {W, pk.Ap, g, C, M, K, ldc};
    nm5_parallel_for(gq_run, &a, N / 32, 1);
}

// ---------------- attention (SME, fp16 KV) ----------------
void nm5_kv_append_f16(uint16_t *Kc, uint16_t *Vc, size_t t, const float *k, const float *v, size_t D) {
    __fp16 *K = (__fp16 *)Kc, *V = (__fp16 *)Vc;
    size_t blk = t / 16, i = t % 16;
    for (size_t d = 0; d < D; d++) {
        K[blk * D * 16 + (d / 2) * 32 + i * 2 + (d & 1)] = (__fp16)k[d];
        V[(t / 2) * D * 2 + d * 2 + (t & 1)] = (__fp16)v[d];
    }
}
size_t nm5_attn_scratch_floats(size_t T) { size_t Tp = (T + 15) & ~(size_t)15; return 16 * Tp + 8 * Tp + 64 * 16 + 16; }
void nm5_attn_decode_f16(const float *q, const uint16_t *Kc, const uint16_t *Vc, size_t T, size_t D, float scale,
                         float *scratch, float *out) {
    size_t Tp = (T + 15) & ~(size_t)15;
    float *St = scratch, *inv = St + 16 * Tp + 8 * Tp + 64 * 16;
    __fp16 *Pp = (__fp16 *)(St + 16 * Tp), *Qp = (__fp16 *)(St + 24 * Tp);
    for (size_t r = 0; r < 16; r++)
        for (size_t d = 0; d < D; d++) Qp[(d / 2) * 32 + r * 2 + (d & 1)] = (__fp16)(q[r * D + d] * scale);
    nm5_attn_scores_sme((const uint16_t *)Qp, Kc, Tp, D, St);
    for (size_t t = T; t < Tp; t++) for (int r = 0; r < 16; r++) St[t * 16 + r] = -1e30f;
    nm5_attn_softmax_pack(St, Tp, (uint16_t *)Pp, inv);
    nm5_attn_pv_sme((const uint16_t *)Pp, Vc, Tp, D, out);
    for (size_t r = 0; r < 16; r++) nm5_scale_f32(out + r * D, inv[r], D);
}

// ---------------- Mamba-2 decode step ----------------
typedef struct { float *h; const float *x, *B, *C, *dt, *A, *D; float *y; size_t P, S, hpg; } ssm_t;
static void ssm_task(void *c, size_t i0, size_t i1, int tid) {
    (void)tid; ssm_t *a = c;
    for (size_t hh = i0; hh < i1; hh++) {
        size_t g = hh / a->hpg;
        nm5_ssm_head_f32(a->h + hh * a->P * a->S, a->x + hh * a->P, a->B + g * a->S, a->C + g * a->S,
                         expf(a->dt[hh] * a->A[hh]), a->dt[hh], a->D[hh], a->y + hh * a->P, a->P, a->S);
    }
}
void nm5_ssm_step_f32(float *h, const float *x, const float *B, const float *C, const float *dt, const float *A,
                      const float *D, float *y, size_t H, size_t P, size_t S, size_t G) {
    ssm_t a = {h, x, B, C, dt, A, D, y, P, S, H / G};
    nm5_parallel_for(ssm_task, &a, H, auto_grain(H));
}

// ---------------- BF16 GEMV ----------------
typedef struct { const uint16_t *W; const uint16_t *xb; float s; float *y; size_t K; } gvb_t;
static void gvb_task(void *c, size_t i0, size_t i1, int tid) {
    (void)tid; gvb_t *a = c;
    nm5_gemv_bf16(a->W + 4 * i0 * a->K, a->xb, a->s, a->y + 4 * i0, 4 * (i1 - i0), a->K, 0);
}
void nm5_mt_gemv_bf16(const uint16_t *W, const float *x, float s, float *y, size_t N, size_t K) {
    static void *bb; static size_t cb;
    uint16_t *xb = grow(&bb, &cb, K * 2);
    nm5_f32_to_bf16(x, xb, K);
    gvb_t a = {W, xb, s, y, K};
    nm5_parallel_for(gvb_task, &a, N / 4, auto_grain(N / 4));
}

// ---------------- adapters for engine/engine.h gemm_fn (single-threaded over rows [n0,n1)) ----------------
// y[m*ldy + n] = scale * sum_k x[m*K+k] W[n,k]. Engine splits n across its threads.
// Prefill (M >= 32) should call nm5_mt_gemm_nvfp4 / nm5_mt_gemm_f32 instead (SME, pool-threaded).
static _Thread_local void *tl_b0, *tl_b1; static _Thread_local size_t tl_c0, tl_c1;
static float dot_tail_fp8(const uint8_t *w, const float *x, int K) {
    float a = 0;
    for (int k = 0; k < K; k++) { uint8_t b = w[k]; int e = (b >> 3) & 15, mm = b & 7;
        float v = e ? ldexpf(1.f + mm / 8.f, e - 7) : ldexpf(mm / 8.f, -6); a += ((b & 0x80) ? -v : v) * x[k]; }
    return a;
}
void nm5_ks_nvfp4(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
    (void)N; size_t per = (size_t)K / 64 * 576;
    int8_t *xq = grow(&tl_b0, &tl_c0, K); float *xs = grow(&tl_b1, &tl_c1, K / 64 * 4);
    for (int m = 0; m < M; m++) {
        nm5_quant_act_q8(x + (size_t)m * K, xq, xs, K);
        nm5_gemv_nvfp4_t16(W + (size_t)(n0 / 16) * per, xq, xs, sc, y + (size_t)m * ldy + n0, (n1 - n0) / 16, K, 0);
    }
}
void nm5_ks_fp8(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
    (void)N; uint16_t *xh = grow(&tl_b0, &tl_c0, (size_t)K * 2); int n4 = n0 + ((n1 - n0) & ~3);
    for (int m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * K; float *ym = y + (size_t)m * ldy;
        nm5_f32_to_f16(xm, xh, K);
        if (n4 > n0) nm5_gemv_fp8(W + (size_t)n0 * K, xh, sc, ym + n0, n4 - n0, K, 0);
        for (int n = n4; n < n1; n++) ym[n] = dot_tail_fp8(W + (size_t)n * K, xm, K) * sc;
    }
}
void nm5_ks_bf16(const uint8_t *W8, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
    (void)N; const uint16_t *W = (const uint16_t *)W8; uint16_t *xb = grow(&tl_b0, &tl_c0, (size_t)K * 2);
    int n4 = n0 + ((n1 - n0) & ~3);
    for (int m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * K; float *ym = y + (size_t)m * ldy;
        nm5_f32_to_bf16(xm, xb, K);
        if (n4 > n0) nm5_gemv_bf16(W + (size_t)n0 * K, xb, sc, ym + n0, n4 - n0, K, 0);
        for (int n = n4; n < n1; n++) { float a = 0; for (int k = 0; k < K; k++) { uint32_t u = (uint32_t)W[(size_t)n * K + k] << 16; float f; memcpy(&f, &u, 4); a += f * xm[k]; } ym[n] = a * sc; }
    }
}
