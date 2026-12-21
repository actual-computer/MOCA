// Correctness tests: every kernel vs scalar reference. Exit code != 0 on failure.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nm5_kernels.h"
#include "ref.h"

static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)rs; }
static float frnd(void) { return (rnd() / 4294967296.f) * 2.f - 1.f; }
static int fails = 0;

static void fill_nvfp4(uint8_t *W, size_t ntiles, size_t K) {
    size_t nc = K / 64;
    for (size_t i = 0; i < ntiles * nc; i++) {
        uint8_t *ch = W + i * 576;
        for (int j = 0; j < 512; j++) ch[j] = rnd();
        for (int j = 0; j < 64; j++) ch[512 + j] = rnd() % 0x7f; // positive e4m3, no NaN (0x7f), incl subnormals
    }
}
static double relerr(const float *a, const float *b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) { num += (a[i] - b[i]) * (double)(a[i] - b[i]); den += (double)b[i] * b[i]; }
    return sqrt(num / (den + 1e-30));
}
static void check(const char *name, double err, double tol) {
    printf("%-40s rel_l2_err=%.3e tol=%.0e %s\n", name, err, tol, err <= tol ? "PASS" : "FAIL");
    if (!(err <= tol)) fails++;
}

static void test_gemv(size_t ntiles, size_t K) {
    size_t N = 16 * ntiles;
    uint8_t *W = malloc(ntiles * (K / 64) * 576);
    float *x = malloc(K * 4), *xd = malloc(K * 4), *xs = malloc(K / 64 * 4);
    int8_t *xq = malloc(K);
    float *y = malloc(N * 4), *yr = malloc(N * 4), *yf = malloc(N * 4);
    fill_nvfp4(W, ntiles, K);
    for (size_t i = 0; i < K; i++) x[i] = frnd() * (1 + (i % 7));
    nm5_quant_act_q8(x, xq, xs, K);
    nm5_ref_dequant_act(xq, xs, xd, K);
    float g = 0.0137f;
    nm5_gemv_nvfp4_t16(W, xq, xs, g, y, ntiles, K, 0);
    nm5_ref_gemv_nvfp4_t16(W, xd, g, yr, ntiles, K);
    nm5_ref_gemv_nvfp4_t16(W, x, g, yf, ntiles, K);
    char nm[96];
    snprintf(nm, sizeof nm, "gemv_nvfp4_t16 N=%zu K=%zu (vs ref, same xq)", N, K);
    check(nm, relerr(y, yr, N), 1e-5);
    snprintf(nm, sizeof nm, "gemv_nvfp4_t16 N=%zu K=%zu (vs fp32 x)", N, K);
    check(nm, relerr(y, yf, N), 2e-2);
    free(W); free(x); free(xd); free(xs); free(xq); free(y); free(yr); free(yf);
}

static void test_rmsnorm(size_t n) {
    float *x = malloc(n * 4), *w = malloc(n * 4), *y = malloc(n * 4), *yr = malloc(n * 4);
    for (size_t i = 0; i < n; i++) { x[i] = frnd() * 3; w[i] = 1 + frnd() * .5f; }
    nm5_rmsnorm_f32(x, w, y, n, 1e-5f);
    nm5_ref_rmsnorm(x, w, yr, n, 1e-5f);
    char nm[64]; snprintf(nm, sizeof nm, "rmsnorm_f32 n=%zu", n);
    check(nm, relerr(y, yr, n), 1e-6);
    free(x); free(w); free(y); free(yr);
}

static void test_sgemm(size_t K, int bf) {
    float *A = malloc(K * 32 * 4), *B = malloc(K * 32 * 4), *C = calloc(32 * 40, 4), *Cr = calloc(32 * 40, 4);
    uint16_t *Ah = malloc(K * 64), *Bh = malloc(K * 64);
    for (size_t i = 0; i < K * 32; i++) {
        A[i] = frnd(); B[i] = frnd();
        if (bf) { // round to bf16 so ref is exact-input
            uint32_t u; memcpy(&u, &A[i], 4); u &= 0xffff0000u; memcpy(&A[i], &u, 4);
            memcpy(&u, &B[i], 4); u &= 0xffff0000u; memcpy(&B[i], &u, 4);
        }
    }
    // Ap/Bp as K x 32 k-major (f32); bf16 packed as (K/2) x 32 x 2
    for (size_t k = 0; k < K; k++)
        for (int i = 0; i < 32; i++) {
            uint32_t u; memcpy(&u, &A[k * 32 + i], 4); Ah[(k / 2) * 64 + i * 2 + (k & 1)] = u >> 16;
            memcpy(&u, &B[k * 32 + i], 4); Bh[(k / 2) * 64 + i * 2 + (k & 1)] = u >> 16;
        }
    size_t ldc = 40;
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++) {
            double s = 0;
            for (size_t k = 0; k < K; k++) s += (double)A[k * 32 + i] * B[k * 32 + j];
            Cr[i * ldc + j] = (float)s;
        }
    if (bf) nm5_bfgemm_sme_32x32(Ah, Bh, C, K, ldc); else nm5_sgemm_sme_32x32(A, B, C, K, ldc);
    char nm[64]; snprintf(nm, sizeof nm, "%s_sme_32x32 K=%zu", bf ? "bfgemm" : "sgemm", K);
    check(nm, relerr(C, Cr, 32 * ldc), 1e-5);
    free(A); free(B); free(C); free(Cr); free(Ah); free(Bh);
}


static float e4m3(uint8_t b) { return nm5_ref_e4m3(b); }
static void test_fp8(size_t N, size_t K, int acc) {
    uint8_t *W = malloc(N * K); float *x = malloc(K * 4), *y = malloc(N * 4), *yr = malloc(N * 4);
    uint16_t *xh = malloc(K * 2);
    for (size_t i = 0; i < N * K; i++) { W[i] = rnd(); if ((W[i] & 0x7f) == 0x7f) W[i] = 0x3c; }
    for (size_t i = 0; i < K; i++) x[i] = frnd() * 3;
    nm5_f32_to_f16(x, xh, K);
    float s = 0.0123f;
    for (size_t n = 0; n < N; n++) {
        double a = 0;
        for (size_t k = 0; k < K; k++) a += (double)e4m3(W[n * K + k]) * (double)(__fp16)x[k];
        yr[n] = (float)(a * s) + (acc ? 1.5f : 0.f); y[n] = 1.5f;
    }
    nm5_gemv_fp8(W, xh, s, y, N, K, acc);
    char nm[64]; snprintf(nm, sizeof nm, "gemv_fp8 N=%zu K=%zu acc=%d", N, K, acc);
    check(nm, relerr(y, yr, N), 1e-5);
    // threaded wrapper (x in fp32)
    nm5_pool_init(4); nm5_mt_gemv_fp8(W, x, s, y, N, K);
    if (!acc) { snprintf(nm, sizeof nm, "mt_gemv_fp8 N=%zu K=%zu", N, K); check(nm, relerr(y, yr, N), 1e-5); }
    free(W); free(x); free(y); free(yr); free(xh);
}
static void test_bf16(size_t N, size_t K) {
    uint16_t *W = malloc(N * K * 2), *xb = malloc(K * 2); float *x = malloc(K * 4), *y = malloc(N * 4), *yr = malloc(N * 4);
    for (size_t i = 0; i < N * K; i++) W[i] = 0x3c00 ^ (rnd() & 0x83ff);
    for (size_t i = 0; i < K; i++) x[i] = frnd();
    nm5_f32_to_bf16(x, xb, K);
    for (size_t n = 0; n < N; n++) { double a = 0;
        for (size_t k = 0; k < K; k++) { uint32_t u = (uint32_t)W[n * K + k] << 16, v = (uint32_t)xb[k] << 16; float f, g; memcpy(&f, &u, 4); memcpy(&g, &v, 4); a += (double)f * g; }
        yr[n] = (float)(a * 0.5); }
    nm5_gemv_bf16(W, xb, 0.5f, y, N, K, 0);
    char nm[64]; snprintf(nm, sizeof nm, "gemv_bf16 N=%zu K=%zu", N, K); check(nm, relerr(y, yr, N), 1e-5);
    nm5_pool_init(3); nm5_mt_gemv_bf16(W, x, 0.5f, y, N, K);
    snprintf(nm, sizeof nm, "mt_gemv_bf16 N=%zu K=%zu", N, K); check(nm, relerr(y, yr, N), 1e-5);
    free(W); free(xb); free(x); free(y); free(yr);
}
static void test_moe(void) {
    int topk = 5; size_t L = 256, I = 384, ub = I / 16 * (L / 64) * 576, db = L / 16 * (I / 64) * 576;
    uint8_t *U = malloc(ub * topk), *Dn = malloc(db * topk);
    fill_nvfp4(U, topk * I / 16, L); fill_nvfp4(Dn, topk * L / 16, I);
    const uint8_t *up[5], *dn[5]; float gu[5], gd[5], w[5];
    float x[256], y[256], yr[256], h[384], hd[384], tmp[256]; int8_t hq[384]; float hs[8];
    for (size_t i = 0; i < L; i++) x[i] = frnd();
    for (int j = 0; j < topk; j++) { up[j] = U + ub * j; dn[j] = Dn + db * j; gu[j] = 0.01f * (j + 1); gd[j] = 0.02f; w[j] = 0.1f + j * 0.05f; }
    // reference: same quantisation pipeline, scalar math
    int8_t xq[256]; float xs[4], xd[256];
    nm5_quant_act_q8(x, xq, xs, L); nm5_ref_dequant_act(xq, xs, xd, L);
    memset(yr, 0, sizeof yr);
    for (int j = 0; j < topk; j++) {
        nm5_ref_gemv_nvfp4_t16(up[j], xd, gu[j], h, I / 16, L);
        for (size_t i = 0; i < I; i++) h[i] = h[i] > 0 ? h[i] * h[i] : 0;
        nm5_quant_act_q8(h, hq, hs, I); nm5_ref_dequant_act(hq, hs, hd, I);
        nm5_ref_gemv_nvfp4_t16(dn[j], hd, gd[j], tmp, L / 16, I);
        for (size_t i = 0; i < L; i++) yr[i] += w[j] * tmp[i];
    }
    nm5_pool_init(3);
    nm5_mt_moe_nvfp4(topk, up, gu, dn, gd, w, x, y, L, I);
    check("mt_moe_nvfp4 top5 256x384 (fused gather)", relerr(y, yr, L), 1e-4);
    free(U); free(Dn);
}
static void test_gemm_mt(int kind) {
    size_t M = 64, N = 96, K = 192;
    float *A = malloc(M * K * 4), *B = malloc(N * K * 4), *C = malloc(M * N * 4), *Cr = malloc(M * N * 4);
    for (size_t i = 0; i < M * K; i++) A[i] = frnd();
    for (size_t i = 0; i < N * K; i++) B[i] = frnd();
    uint8_t *W = 0; float g = 0.37f;
    if (kind == 2) { // nvfp4 weights: reference uses the dequantised weights
        W = malloc(N / 16 * (K / 64) * 576); fill_nvfp4(W, N / 16, K);
        for (size_t n = 0; n < N; n++) for (size_t k = 0; k < K; k++) {
            size_t t = n / 16, r = n % 16, c = k / 64, kk = k % 64; const uint8_t *ch = W + (t * (K / 64) + c) * 576;
            uint8_t b = ch[32 * r + kk / 2];
            B[n * K + k] = nm5_ref_e2m1((kk & 1) ? b >> 4 : b & 15) * nm5_ref_e4m3(ch[512 + 4 * r + kk / 16]) * g;
        }
    }
    if (kind >= 1) for (size_t i = 0; i < M * K; i++) { uint32_t u; memcpy(&u, &A[i], 4); u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u; memcpy(&A[i], &u, 4); }
    if (kind == 1) for (size_t i = 0; i < N * K; i++) { uint32_t u; memcpy(&u, &B[i], 4); u &= 0xffff0000u; memcpy(&B[i], &u, 4); }
    for (size_t m = 0; m < M; m++) for (size_t n = 0; n < N; n++) {
        double s = 0; for (size_t k = 0; k < K; k++) s += (double)A[m * K + k] * B[n * K + k]; Cr[m * N + n] = (float)s; }
    nm5_pool_init(5);
    if (kind < 2) nm5_mt_gemm_f32(A, B, C, M, N, K, kind); else nm5_mt_gemm_nvfp4(W, A, g, C, M, N, K, N);
    static const char *nm[] = {"mt_gemm_f32 64x96x192", "mt_gemm_bf16 64x96x192", "mt_gemm_nvfp4 64x96x192"};
    check(nm[kind], relerr(C, Cr, M * N), 1e-5);
    free(A); free(B); free(C); free(Cr); free(W);
}
static void test_elem(void) {
    size_t n = 1024; float x[1024], z[1024], w[1024], y[1024], r[1024];
    for (size_t i = 0; i < n; i++) { x[i] = frnd() * 20; z[i] = frnd() * 8; w[i] = 1 + frnd() * .3f; }
    nm5_silu_f32(z, y, n);
    for (size_t i = 0; i < n; i++) r[i] = z[i] / (1 + expf(-z[i]));
    check("silu_f32 n=1024", relerr(y, r, n), 1e-6);
    memcpy(y, x, sizeof y); nm5_softmax_f32(y, n);
    { double m = -1e30, s = 0; for (size_t i = 0; i < n; i++) if (x[i] > m) m = x[i];
      for (size_t i = 0; i < n; i++) s += exp(x[i] - m); for (size_t i = 0; i < n; i++) r[i] = (float)(exp(x[i] - m) / s); }
    check("softmax_f32 n=1024", relerr(y, r, n), 1e-6);
    nm5_relu2_f32(x, y, n); for (size_t i = 0; i < n; i++) r[i] = x[i] > 0 ? x[i] * x[i] : 0;
    check("relu2_f32 n=1024", relerr(y, r, n), 1e-7);
    nm5_rmsnorm_gated_f32(x, z, w, y, n, 256, 1e-5f);
    for (size_t g0 = 0; g0 < n; g0 += 256) { double s = 0; float gg[256];
        for (int i = 0; i < 256; i++) { gg[i] = x[g0 + i] * z[g0 + i] / (1 + expf(-z[g0 + i])); s += (double)gg[i] * gg[i]; }
        float rr = 1.f / sqrtf((float)(s / 256) + 1e-5f); for (int i = 0; i < 256; i++) r[g0 + i] = gg[i] * rr * w[g0 + i]; }
    check("rmsnorm_gated_f32 n=1024 gs=256", relerr(y, r, n), 1e-6);
}
static void test_ssm(void) {
    size_t H = 16, P = 64, S = 128, G = 4;
    float *h = malloc(H * P * S * 4), *hr = malloc(H * P * S * 4), x[16 * 64], B[4 * 128], C[4 * 128], y[16 * 64], yr[16 * 64], dt[16], A[16], D[16];
    for (size_t i = 0; i < H * P * S; i++) hr[i] = h[i] = frnd();
    for (size_t i = 0; i < H * P; i++) x[i] = frnd();
    for (size_t i = 0; i < G * S; i++) { B[i] = frnd(); C[i] = frnd(); }
    for (size_t i = 0; i < H; i++) { dt[i] = 0.01f + 0.01f * i; A[i] = -0.5f - i; D[i] = 0.3f * i; }
    for (size_t hh = 0; hh < H; hh++) { size_t g = hh / (H / G); float da = expf(dt[hh] * A[hh]);
        for (size_t p = 0; p < P; p++) { double acc = 0; float *hv = hr + (hh * P + p) * S;
            for (size_t s = 0; s < S; s++) { hv[s] = da * hv[s] + dt[hh] * x[hh * P + p] * B[g * S + s]; acc += (double)hv[s] * C[g * S + s]; }
            yr[hh * P + p] = (float)acc + D[hh] * x[hh * P + p]; } }
    nm5_pool_init(4);
    nm5_ssm_step_f32(h, x, B, C, dt, A, D, y, H, P, S, G);
    check("ssm_step y H=16 P=64 S=128 G=4", relerr(y, yr, H * P), 1e-5);
    check("ssm_step state", relerr(h, hr, H * P * S), 1e-6);
    free(h); free(hr);
}
static void test_attn(size_t T) {
    size_t D = 128, Tp = (T + 15) & ~(size_t)15;
    uint16_t *Kc = calloc(Tp * D, 2), *Vc = calloc(Tp * D, 2);
    float *K = malloc(T * D * 4), *V = malloc(T * D * 4), q[16 * 128], o[16 * 128], orf[16 * 128];
    float *sc = malloc(nm5_attn_scratch_floats(T) * 4);
    for (size_t i = 0; i < T * D; i++) { K[i] = (float)(__fp16)frnd(); V[i] = (float)(__fp16)frnd(); }
    for (size_t t = 0; t < T; t++) nm5_kv_append_f16(Kc, Vc, t, K + t * D, V + t * D, D);
    for (size_t i = 0; i < 16 * D; i++) q[i] = frnd() * 4;
    float scale = 1 / sqrtf((float)D);
    for (int r = 0; r < 16; r++) {
        double *s = malloc(T * 8), m = -1e30, sum = 0;
        for (size_t t = 0; t < T; t++) { double a = 0; for (size_t d = 0; d < D; d++) a += q[r * D + d] * (double)K[t * D + d]; s[t] = a * scale; if (s[t] > m) m = s[t]; }
        for (size_t t = 0; t < T; t++) { s[t] = exp(s[t] - m); sum += s[t]; }
        for (size_t d = 0; d < D; d++) { double a = 0; for (size_t t = 0; t < T; t++) a += s[t] * V[t * D + d]; orf[r * D + d] = (float)(a / sum); }
        free(s);
    }
    nm5_attn_decode_f16(q, Kc, Vc, T, D, scale, sc, o);
    char nm[64]; snprintf(nm, sizeof nm, "attn_decode_f16 (SME) T=%zu D=128", T);
    check(nm, relerr(o, orf, 16 * D), 3e-3);   // fp16 q/k/v/p rounding
    free(Kc); free(Vc); free(K); free(V); free(sc);
}

int main(void) {
    test_gemv(1, 64); test_gemv(2, 256); test_gemv(5, 4096); test_gemv(64, 2688);
    test_rmsnorm(16); test_rmsnorm(4096);
    test_sgemm(2, 0); test_sgemm(64, 0); test_sgemm(1000, 0);
    test_sgemm(2, 1); test_sgemm(64, 1); test_sgemm(1000, 1);
    test_fp8(4, 32, 0); test_fp8(64, 4096, 0); test_fp8(36, 8192, 1);
    test_bf16(4, 32); test_bf16(1024, 4096); test_bf16(512, 4096);
    test_moe();
    test_gemm_mt(0); test_gemm_mt(1); test_gemm_mt(2);
    test_elem(); test_ssm();
    test_attn(16); test_attn(37); test_attn(200); test_attn(1000);
    printf("%s (%d failures)\n", fails ? "FAILED" : "ALL PASS", fails);
    return fails != 0;
}
