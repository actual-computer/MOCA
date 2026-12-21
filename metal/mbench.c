// Role G microbench + correctness for metal/nm5.metal. Usage: mbench [all|nvfp4|fp8|bf16|moe|ssm|attn] [reps]
// Correctness: small shapes vs scalar C references (same math as engine/ops.c ref kernels).
// Bandwidth: decode-shaped dispatches over distinct weights spanning > 2 GB (no SLC reuse), all
// in one command buffer; GB/s = bytes read (+written state) / GPU time (GPUEndTime - GPUStartTime).
#include "nm5_metal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rs = 88172645463325252ull;
static inline uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void fill(void *p, size_t n) { uint64_t *u = p; for (size_t i = 0; i < n / 8; i++) u[i] = rnd(); }
static float frnd(void) { return (float)((rnd() >> 11) * (1.0 / 9007199254740992.0)) * 2 - 1; }

static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
static float E4M3(uint8_t b) { int s = b & 0x80, e = (b >> 3) & 15, m = b & 7; float v = e == 0 ? ldexpf(m / 8.f, -6) : ldexpf(1 + m / 8.f, e - 7); return s ? -v : v; }
static const float FP4[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
static float bf(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }

static void ref_nvfp4(const uint8_t *W, int N, int K, float sc, const float *x, float *y) {
  int kt = K / 64;
  for (int t = 0; t < N / 16; t++) {
    float acc[16] = {0};
    for (int k = 0; k < kt; k++) {
      const uint8_t *tile = W + ((size_t)t * kt + k) * 576, *scl = tile + 512;
      for (int r = 0; r < 16; r++)
        for (int g = 0; g < 4; g++) {
          float p = 0;
          for (int j = 0; j < 8; j++) { uint8_t b = tile[r * 32 + g * 8 + j]; p += FP4[b & 15] * x[k * 64 + g * 16 + 2 * j] + FP4[b >> 4] * x[k * 64 + g * 16 + 2 * j + 1]; }
          acc[r] += p * E4M3(scl[r * 4 + g]);
        }
    }
    for (int r = 0; r < 16; r++) y[t * 16 + r] = acc[r] * sc;
  }
}
static void sanitize_nvfp4(uint8_t *W, int N, int K) {   // scales: non-negative, finite, moderate
  size_t nt = (size_t)N / 16 * (K / 64);
  for (size_t t = 0; t < nt; t++) for (int i = 0; i < 64; i++) W[t * 576 + 512 + i] = 0x20 + (W[t * 576 + 512 + i] & 0x1f);
}
static double relerr(const float *a, const float *b, int n) {
  double num = 0, den = 0; for (int i = 0; i < n; i++) { num += (a[i] - b[i]) * (double)(a[i] - b[i]); den += (double)b[i] * b[i]; }
  return sqrt(num / (den + 1e-30));
}
static int fails;
static void report(const char *name, double e, double tol) { printf("check %-8s rel_l2 %.2e %s\n", name, e, e < tol ? "ok" : "FAIL"); if (e >= tol) fails++; }

static float *xs; static uint16_t *xh;
static void mkx(int K) { for (int i = 0; i < K; i++) { xs[i] = frnd(); xh[i] = f2h(xs[i]); xs[i] = h2f(xh[i]); } }

static void check_all(void) {
  uint8_t *W = nm5_mtl_alloc(64 << 20); float *y = nm5_mtl_alloc(1 << 20), *yr = malloc(1 << 20);
  fill(W, 64 << 20);
  int N = 512, K = 2688;   // nvfp4
  sanitize_nvfp4(W, N, K); mkx(K);
  nm5_mtl_begin(); nm5_mtl_nvfp4(W, N, K, 0.37f, xh, y, 0); nm5_mtl_end();
  ref_nvfp4(W, N, K, 0.37f, xs, yr); report("nvfp4", relerr(y, yr, N), 1e-4);
  // fp8
  N = 300; K = 4096; mkx(K);
  for (size_t i = 0; i < (size_t)N * K; i++) if ((W[i] & 0x7f) == 0x7f) W[i] = 0;
  nm5_mtl_begin(); nm5_mtl_fp8(W, N, K, 0.01f, xh, y, 0); nm5_mtl_end();
  for (int n = 0; n < N; n++) { double a = 0; for (int k = 0; k < K; k++) a += E4M3(W[(size_t)n * K + k]) * xs[k]; yr[n] = a * 0.01f; }
  report("fp8", relerr(y, yr, N), 1e-4);
  // bf16 (moderate values)
  N = 512; K = 4096; mkx(K); uint16_t *Wb = (uint16_t *)W;
  for (size_t i = 0; i < (size_t)N * K; i++) { float f = frnd(); uint32_t u; memcpy(&u, &f, 4); Wb[i] = u >> 16; }
  nm5_mtl_begin(); nm5_mtl_bf16(W, N, K, 1.0f, xh, y, 0); nm5_mtl_end();
  for (int n = 0; n < N; n++) { double a = 0; for (int k = 0; k < K; k++) a += bf(Wb[(size_t)n * K + k]) * xs[k]; yr[n] = a; }
  report("bf16", relerr(y, yr, N), 1e-4);
  // MoE: 6 experts, I=2688, L=1024; experts at 3.1 MB strides
  fill(W, 64 << 20);
  int I = 2688, L = 1024, k = 6; size_t eb = (size_t)I * L / 2 * 9 / 8;
  const void *up[6], *dn[6]; float cu[6], cd[6];
  for (int j = 0; j < k; j++) { up[j] = W + (2 * j + 1) * eb * 1; dn[j] = W + (2 * j + 2) * eb; cu[j] = 0.05f * (j + 1); cd[j] = 0.3f / (j + 1); sanitize_nvfp4((uint8_t *)up[j], I, L); sanitize_nvfp4((uint8_t *)dn[j], L, I); }
  // make up-proj outputs moderate: scale its fp4 scales down
  for (int j = 0; j < k; j++) { uint8_t *u = (uint8_t *)up[j]; for (size_t t = 0; t < (size_t)I / 16 * (L / 64); t++) for (int i = 0; i < 64; i++) u[t * 576 + 512 + i] = 0x18 + (u[t * 576 + 512 + i] & 7); }
  mkx(L);
  uint16_t *hb = nm5_mtl_alloc(k * I * 2);
  nm5_mtl_begin(); nm5_mtl_moe(up, dn, cu, cd, k, I, L, xh, hb, y, 0); nm5_mtl_end();
  float *h = malloc(I * 4), *hx = malloc(I * 4), *t = malloc(L * 4);
  for (int i = 0; i < L; i++) yr[i] = 0;
  for (int j = 0; j < k; j++) {
    ref_nvfp4(up[j], I, L, cu[j], xs, h);
    for (int i = 0; i < I; i++) { float v = h[i] > 0 ? h[i] * h[i] : 0; hx[i] = h2f(f2h(v)); }
    ref_nvfp4(dn[j], L, I, cd[j], hx, t);
    for (int i = 0; i < L; i++) yr[i] += t[i];
  }
  report("moe", relerr(y, yr, L), 1e-3);
  // SSM: NH 128, HD 64, NS 128, G 8 (state from random), conv + ssm + gate
  int NH = 128, HD = 64, NS = 128, G = 8, MI = NH * HD, CD = MI + 2 * G * NS;
  size_t ssz = (size_t)NH * HD * NS;
  float *S = nm5_mtl_alloc(ssz * 4), *S0 = malloc(ssz * 4), *zx = nm5_mtl_alloc((MI + CD + NH) * 4), *cst = nm5_mtl_alloc(3 * CD * 4);
  float *cw = nm5_mtl_alloc(CD * 16), *cb = nm5_mtl_alloc(CD * 4), *xbc = nm5_mtl_alloc(CD * 4), *dtb = nm5_mtl_alloc(NH * 4), *dts = nm5_mtl_alloc(NH * 4);
  float *A = nm5_mtl_alloc(NH * 4), *D = nm5_mtl_alloc(NH * 4), *ys = nm5_mtl_alloc(MI * 4);
  for (size_t i = 0; i < ssz; i++) S0[i] = S[i] = frnd();
  for (int i = 0; i < MI + CD + NH; i++) zx[i] = frnd() * 2;
  float *cst0 = malloc(3 * CD * 4); for (int i = 0; i < 3 * CD; i++) cst0[i] = cst[i] = frnd();
  for (int i = 0; i < CD * 4; i++) cw[i] = frnd() * .5f;
  for (int i = 0; i < CD; i++) cb[i] = frnd() * .1f;
  for (int i = 0; i < NH; i++) { dtb[i] = frnd(); A[i] = -expf(frnd()); D[i] = frnd(); }
  nm5_mtl_begin(); nm5_mtl_mamba_conv(zx, cst, cw, cb, xbc, dtb, dts, MI, CD, NH); nm5_mtl_mamba_ssm(S, xbc, dts, A, D, zx, ys, NH, HD, NS, G); nm5_mtl_end();
  float *xr = malloc(CD * 4), *yy = malloc(MI * 4);
  for (int c = 0; c < CD; c++) { float a = cb[c] + cw[c * 4] * cst0[c] + cw[c * 4 + 1] * cst0[CD + c] + cw[c * 4 + 2] * cst0[2 * CD + c] + cw[c * 4 + 3] * zx[MI + c]; xr[c] = a / (1 + expf(-a)); }
  for (int hh = 0; hh < NH; hh++) {
    float d = zx[MI + CD + hh] + dtb[hh]; d = d > 20 ? d : log1pf(expf(d));
    float dA = expf(d * A[hh]); int g = hh / (NH / G);
    for (int p = 0; p < HD; p++) {
      float x = xr[hh * HD + p], acc = 0; float *st = S0 + ((size_t)hh * HD + p) * NS;
      for (int n = 0; n < NS; n++) { st[n] = st[n] * dA + d * x * xr[MI + g * NS + n]; acc += st[n] * xr[MI + G * NS + g * NS + n]; }
      float z = zx[hh * HD + p]; yy[hh * HD + p] = (acc + D[hh] * x) * (z / (1 + expf(-z)));
    }
  }
  report("mamba_y", relerr(ys, yy, MI), 1e-5); report("mamba_S", relerr(S, S0, (int)ssz), 1e-5);
  // attention: 32 q heads, 2 kv, T=777 of ctx 1024
  int NQ = 32, NKV = 2, CTX = 1024, T = 777;
  float *qv = nm5_mtl_alloc(NQ * 128 * 4); uint16_t *Kc = nm5_mtl_alloc(NKV * CTX * 256), *Vc = nm5_mtl_alloc(NKV * CTX * 256), *ao = nm5_mtl_alloc(NQ * 256);
  for (int i = 0; i < NQ * 128; i++) qv[i] = frnd() * 3;
  for (int i = 0; i < NKV * CTX * 128; i++) { Kc[i] = f2h(frnd()); Vc[i] = f2h(frnd()); }
  nm5_mtl_begin(); nm5_mtl_attn(qv, Kc, Vc, ao, NQ, NKV, T, CTX); nm5_mtl_end();
  float *ar = malloc(NQ * 128 * 4), *ag = malloc(NQ * 128 * 4), *sc = malloc(T * 4);
  for (int hq = 0; hq < NQ; hq++) {
    int kv = hq / (NQ / NKV); float m = -INFINITY, l = 0;
    for (int t2 = 0; t2 < T; t2++) { float s = 0; for (int d = 0; d < 128; d++) s += qv[hq * 128 + d] * h2f(Kc[((size_t)kv * CTX + t2) * 128 + d]); sc[t2] = s / sqrtf(128); if (sc[t2] > m) m = sc[t2]; }
    for (int t2 = 0; t2 < T; t2++) { sc[t2] = expf(sc[t2] - m); l += sc[t2]; }
    for (int d = 0; d < 128; d++) { double a = 0; for (int t2 = 0; t2 < T; t2++) a += sc[t2] * h2f(Vc[((size_t)kv * CTX + t2) * 128 + d]); ar[hq * 128 + d] = a / l; ag[hq * 128 + d] = h2f(ao[hq * 128 + d]); }
  }
  report("attn", relerr(ag, ar, NQ * 128), 2e-3);
  // router
  float *lg = nm5_mtl_alloc(512 * 4), *bias = nm5_mtl_alloc(512 * 4), *wt = nm5_mtl_alloc(64 * 4); uint32_t *ix = nm5_mtl_alloc(64 * 4);
  for (int i = 0; i < 512; i++) { lg[i] = frnd() * 4; bias[i] = frnd() * .1f; }
  nm5_mtl_begin(); nm5_mtl_router(lg, bias, ix, wt, 512, 22, 5.0f, 1); nm5_mtl_end();
  int used[512] = {0}, ok = 1; float sum = 0;
  for (int j = 0; j < 22; j++) {
    int best = -1; float bv = -1e30f;
    for (int e = 0; e < 512; e++) { float s = 1 / (1 + expf(-lg[e])); if (!used[e] && s + bias[e] > bv) { bv = s + bias[e]; best = e; } }
    used[best] = 1; if ((int)ix[j] != best) ok = 0; sum += 1 / (1 + expf(-lg[best]));
  }
  float w0 = 1 / (1 + expf(-lg[ix[0]])) / sum * 5;
  report("router", ok ? fabsf(wt[0] - w0) / w0 : 1.0, 1e-5);
}

// ---------- bandwidth ----------
static uint8_t *BIG; static size_t BIGSZ = (size_t)6 << 30;
static void bw(const char *name, double bytes, int reps, void (*enc)(int)) {
  double best = 1e30, sum = 0;
  for (int r = 0; r < reps; r++) { nm5_mtl_begin(); enc(r); nm5_mtl_end(); double ms = nm5_mtl_last_gpu_ms(); sum += ms; if (ms < best) best = ms; }
  printf("bw %-26s %7.1f MB  best %7.3f ms %6.1f GB/s (%4.1f%% of 587)  mean %6.1f GB/s\n", name, bytes / 1e6, best,
         bytes / best / 1e6, bytes / best / 1e6 / 587.3 * 100, bytes / (sum / reps) / 1e6);
}
static void *Y; static uint16_t *Hb;
#define NCOPY(sz) ((int)(BIGSZ / (sz)) > 64 ? 64 : (int)(BIGSZ / (sz)))
static size_t sz_nv_sh, sz_fp8, sz_fp8o, sz_bf;
static void e_nv_shared(int r) { (void)r; size_t s = sz_nv_sh; int n = (int)(BIGSZ / s); if (n > 160) n = 160;
  for (int i = 0; i < n; i++) nm5_mtl_nvfp4(BIG + i * s, 5376, 4096, 1.f, xh, Y, 0); }
static void e_nv_big(int r) { (void)r; size_t s = (size_t)131072 * 4096 / 2 * 9 / 8; for (int i = 0; i < 12; i++) nm5_mtl_nvfp4(BIG + i * s, 131072, 4096, 1.f, xh, Y, 0); }
static void e_fp8_in(int r) { (void)r; for (int i = 0; i < 40; i++) nm5_mtl_fp8(BIG + i * sz_fp8, 18560, 4096, 1.f, xh, Y, 0); }
static void e_fp8_out(int r) { (void)r; for (int i = 0; i < 120; i++) nm5_mtl_fp8(BIG + i * sz_fp8o, 4096, 8192, 1.f, xh, Y, 0); }
static void e_fp8_lm(int r) { (void)r; for (int i = 0; i < 8; i++) nm5_mtl_fp8(BIG + (size_t)i * 131072 * 4096, 131072, 4096, 1.f, xh, Y, 0); }
static void e_bf(int r) { (void)r; for (int i = 0; i < 400; i++) nm5_mtl_bf16(BIG + i * sz_bf, 1024, 4096, 1.f, xh, Y, 0); }
static void e_bf_gate(int r) { (void)r; for (int i = 0; i < 400; i++) nm5_mtl_bf16(BIG + i * sz_bf / 2, 512, 4096, 1.f, xh, Y, 0); }
static void e_bf_fc2(int r) { (void)r; for (int i = 0; i < 400; i++) nm5_mtl_bf16(BIG + i * sz_bf, 4096, 1024, 1.f, xh, Y, 0); }
static int sel[40][22];
static void e_moe(int r) {
  size_t eb = (size_t)2688 * 1024 / 2 * 9 / 8, span = (2 * eb + 16383) / 16384 * 16384;
  for (int l = 0; l < 40; l++) {
    const void *up[22], *dn[22]; float c[22];
    uint8_t *lb = BIG + (size_t)(l % 3) * 512 * span;   // 3 distinct 1.6 GB expert pools
    for (int j = 0; j < 22; j++) { int e = sel[(l + r) % 40][j]; dn[j] = lb + e * span; up[j] = lb + e * span + eb; c[j] = 1.f; }
    nm5_mtl_moe(up, dn, c, c, 22, 2688, 1024, xh, Hb, Y, 0);
  }
}
static float *Sst[40], *xbc_, *dts_, *A_, *D_, *z_, *ys_;
static void e_ssm(int r) { (void)r; for (int l = 0; l < 40; l++) nm5_mtl_mamba_ssm(Sst[l], xbc_, dts_, A_, D_, z_, ys_, 128, 64, 128, 8); }
static float *la, *lb;
static void e_lat(int r) { (void)r; for (int i = 0; i < 1000; i++) nm5_mtl_add(la, lb, 4096); }
static void e_lat_ind(int r) { (void)r; for (int i = 0; i < 1000; i++) nm5_mtl_add(la + 4096 * (i % 200), lb, 4096); }
static float *q_; static uint16_t *K_[8], *V_[8], *ao_;
static void e_attn(int r) { (void)r; for (int l = 0; l < 8; l++) nm5_mtl_attn(q_, K_[l], V_[l], ao_, 32, 2, 4096, 4096); }

int main(int argc, char **argv) {
  const char *what = argc > 1 ? argv[1] : "all";
  int reps = argc > 2 ? atoi(argv[2]) : 10;
  if (nm5_mtl_init(argc > 3 ? argv[3] : "metal/build/nm5.metallib")) return 1;
  printf("device %s\n", nm5_mtl_device_name());
  xs = malloc(65536 * 4); xh = nm5_mtl_alloc(65536 * 2);
  int all = !strcmp(what, "all");
  if (all || !strcmp(what, "check")) check_all();
  if (!strcmp(what, "check")) return fails;
  BIG = nm5_mtl_alloc(BIGSZ); fill(BIG, BIGSZ);
  Y = nm5_mtl_alloc(1 << 22); Hb = nm5_mtl_alloc(22 * 2688 * 2);
  mkx(8192);
  sz_nv_sh = (size_t)5376 * 4096 / 2 * 9 / 8; sz_fp8 = (size_t)18560 * 4096; sz_fp8o = (size_t)4096 * 8192; sz_bf = (size_t)1024 * 4096 * 2;
  if (all || !strcmp(what, "nvfp4")) { bw("nvfp4 shared-up 5376x4096", 160.0 * sz_nv_sh, reps, e_nv_shared);
    bw("nvfp4 131072x4096 x12", 12.0 * 131072 * 4096 / 2 * 9 / 8, reps, e_nv_big); }
  if (all || !strcmp(what, "moe")) {
    for (int l = 0; l < 40; l++) for (int j = 0; j < 22; j++) { int e, dup; do { e = rnd() % 512; dup = 0; for (int i = 0; i < j; i++) dup |= sel[l][i] == e; } while (dup); sel[l][j] = e; }
    bw("moe 22/512 x40 layers", 40.0 * 22 * 2 * 2688 * 1024 / 2 * 9 / 8, reps, e_moe);
  }
  if (all || !strcmp(what, "fp8")) {
    bw("fp8 in_proj 18560x4096 x40", 40.0 * sz_fp8, reps, e_fp8_in);
    bw("fp8 out_proj 4096x8192 x120", 120.0 * sz_fp8o, reps, e_fp8_out);
    bw("fp8 lm_head 131072x4096 x8", 8.0 * 131072 * 4096, reps, e_fp8_lm);
  }
  if (all || !strcmp(what, "bf16")) {
    bw("bf16 fc1 1024x4096 x400", 400.0 * sz_bf, reps, e_bf);
    bw("bf16 gate 512x4096 x400", 400.0 * sz_bf / 2, reps, e_bf_gate);
    bw("bf16 fc2 4096x1024 x400", 400.0 * sz_bf, reps, e_bf_fc2);
  }
  if (all || !strcmp(what, "ssm")) {
    for (int l = 0; l < 40; l++) Sst[l] = (float *)(BIG + (size_t)l * (4 << 20));
    xbc_ = nm5_mtl_alloc(10240 * 4); dts_ = nm5_mtl_alloc(512); A_ = nm5_mtl_alloc(512); D_ = nm5_mtl_alloc(512); z_ = nm5_mtl_alloc(8192 * 4); ys_ = nm5_mtl_alloc(8192 * 4);
    memset(Sst[0], 0, (size_t)40 * (4 << 20));
    bw("mamba ssm step x40 (r+w)", 40.0 * 2 * (4 << 20), reps, e_ssm);
  }
  if (all || !strcmp(what, "attn")) {
    q_ = nm5_mtl_alloc(32 * 128 * 4); ao_ = nm5_mtl_alloc(32 * 256);
    for (int l = 0; l < 8; l++) { K_[l] = (uint16_t *)(BIG + (size_t)(2 * l) * (2 << 20)); V_[l] = (uint16_t *)(BIG + (size_t)(2 * l + 1) * (2 << 20)); }
    memset(BIG, 0, 32 << 20);
    bw("attn ctx4096 x8 (fp16 KV)", 8.0 * 2 * 2 * 4096 * 128 * 2, reps, e_attn);
  }
  if (all || !strcmp(what, "lat")) {
    la = nm5_mtl_alloc(4096 * 4 * 200); lb = nm5_mtl_alloc(4096 * 4);
    bw("1000 dependent tiny adds", 1000.0 * 4096 * 12, reps, e_lat);
    int d, b; nm5_mtl_stats(&d, &b); printf("  dispatches %d barriers %d (cumulative)\n", d, b);
    bw("1000 independent tiny adds", 1000.0 * 4096 * 12, reps, e_lat_ind);
    nm5_mtl_stats(&d, &b); printf("  dispatches %d barriers %d (cumulative)\n", d, b);
  }
  return fails;
}
