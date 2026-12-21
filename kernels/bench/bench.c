// Kernel microbenchmarks: GB/s (bytes streamed) and GFLOP/s, single + multi-thread.
// Run: ./build/bench [substring]   Results + commands: kernels/M5-SME-NOTES.md
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nm5_kernels.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)rs; }
static float frnd(void) { return (rnd() % 2000) / 1000.f - 1; }
static void fill(uint8_t *p, size_t n, int nvfp4) {
    for (size_t i = 0; i < n; i++) p[i] = rnd();
    if (nvfp4) { for (size_t c = 0; c < n / 576; c++) for (int j = 0; j < 64; j++) p[c * 576 + 512 + j] &= 0x3f; }
    else for (size_t i = 0; i < n; i++) if ((p[i] & 0x7f) == 0x7f) p[i] = 0;
}
static const char *only = "all";
static int want(const char *n) { return !strcmp(only, "all") || strstr(n, only); }

// 64 distinct 4096x4096 matrices: working set 0.6 GB (nvfp4) / 1.07 GB (fp8) >> SLC => DRAM stream.
#define NMAT 64
static void bench_gemv(int nth, int fp8) {
    size_t N = 4096, K = 4096, bytes = fp8 == 2 ? N * K * 2 : fp8 ? N * K : N / 16 * (K / 64) * 576;
    static uint8_t *W[3][NMAT];
    if (!W[fp8][0]) for (int i = 0; i < NMAT; i++) { W[fp8][i] = aligned_alloc(16384, bytes); fill(W[fp8][i], bytes, !fp8); if (fp8 == 2) for (size_t j = 0; j < bytes; j += 2) W[fp8][i][j + 1] = 0x3c ^ (W[fp8][i][j + 1] & 0x83); }
    float *x = malloc(K * 4), *y = malloc(N * 4);
    for (size_t i = 0; i < K; i++) x[i] = frnd();
    nm5_pool_init(nth);
    int reps = 5; double t0 = 0;
    for (int r = -1; r < reps; r++) {
        if (r == 0) t0 = now();
        for (int i = 0; i < NMAT; i++) {
            if (fp8 == 2) nm5_mt_gemv_bf16((const uint16_t *)W[fp8][i], x, 1.f, y, N, K); else if (fp8) nm5_mt_gemv_fp8(W[fp8][i], x, 1.f, y, N, K); else nm5_mt_gemv_nvfp4(W[fp8][i], x, 1.f, y, N, K);
        }
    }
    double dt = now() - t0;
    printf("gemv_%-6s 4096x4096 x%d  threads=%2d  %7.1f GB/s  %7.1f GFLOP/s\n", fp8 == 2 ? "bf16" : fp8 ? "fp8" : "nvfp4", NMAT, nth,
           (double)bytes * NMAT * reps / dt / 1e9, 2.0 * N * K * NMAT * reps / dt / 1e9);
    free(x); free(y);
}
// MoE decode, real expert shapes: 22 of 512 experts, latent 1024 -> 2688 (relu2) -> 1024.
static void bench_moe(int nth) {
    const int E = 512, TOPK = 22, L = 1024, I = 2688;
    size_t up_b = I / 16 * (L / 64) * 576, dn_b = L / 16 * (I / 64) * 576;
    static uint8_t *Wu, *Wd;
    if (!Wu) { Wu = aligned_alloc(16384, up_b * E); Wd = aligned_alloc(16384, dn_b * E); fill(Wu, up_b * E, 1); fill(Wd, dn_b * E, 1); }
    float x[1024], y[1024]; for (int i = 0; i < L; i++) x[i] = frnd();
    const uint8_t *up[22], *dn[22]; float w[22], gu[22], gd[22];
    nm5_pool_init(nth);
    int iters = 300; double t0 = 0;
    for (int it = -20; it < iters; it++) {
        if (it == 0) t0 = now();
        for (int j = 0; j < TOPK; j++) { int e = rnd() % E; up[j] = Wu + up_b * e; dn[j] = Wd + dn_b * e; w[j] = 1.f / TOPK; gu[j] = gd[j] = 1.f; }
        nm5_mt_moe_nvfp4(TOPK, up, gu, dn, gd, w, x, y, L, I);
    }
    double dt = now() - t0;
    printf("moe_nvfp4  E=512 top22 1024x2688 threads=%2d  %7.1f GB/s  %7.1f us/layer\n", nth,
           (double)(up_b + dn_b) * TOPK * iters / dt / 1e9, dt / iters * 1e6);
}
static void bench_gemm(int nth, int kind) { // 0 f32, 1 bf16, 2 nvfp4
    size_t M = 512, N = 4096, K = 4096;
    float *A = malloc(M * K * 4), *B = kind < 2 ? malloc(N * K * 4) : 0, *C = malloc(M * N * 4);
    uint8_t *W = 0;
    for (size_t i = 0; i < M * K; i++) A[i] = frnd();
    if (B) for (size_t i = 0; i < N * K; i++) B[i] = frnd();
    else { size_t b = N / 16 * (K / 64) * 576; W = aligned_alloc(16384, b); fill(W, b, 1); }
    nm5_pool_init(nth);
    int reps = 3; double t0 = 0;
    for (int r = -1; r < reps; r++) {
        if (r == 0) t0 = now();
        if (kind < 2) nm5_mt_gemm_f32(A, B, C, M, N, K, kind); else nm5_mt_gemm_nvfp4(W, A, 1.f, C, M, N, K, N);
    }
    double dt = now() - t0;
    static const char *nm[] = {"f32", "bf16", "nvfp4"};
    printf("gemm_%-5s M=%zu N=%zu K=%zu threads=%2d  %7.1f GFLOP/s (incl. packing/dequant)\n", nm[kind], M, N, K, nth,
           2.0 * M * N * K * reps / dt / 1e9);
    free(A); free(B); free(C); free(W);
}
static void bench_attn(size_t T) {
    size_t D = 128;
    uint16_t *Kc = calloc(T * D, 2), *Vc = calloc(T * D, 2);
    float k[128], v[128];
    for (size_t t = 0; t < T; t++) { for (size_t d = 0; d < D; d++) { k[d] = frnd(); v[d] = frnd(); } nm5_kv_append_f16(Kc, Vc, t, k, v, D); }
    float *q = malloc(16 * D * 4), *o = malloc(16 * D * 4), *sc = malloc(nm5_attn_scratch_floats(T) * 4);
    for (size_t i = 0; i < 16 * D; i++) q[i] = frnd();
    int reps = 2000000 / T + 5; double t0 = 0;
    for (int r = -2; r < reps; r++) { if (r == 0) t0 = now(); nm5_attn_decode_f16(q, Kc, Vc, T, D, 0.0884f, sc, o); }
    double dt = (now() - t0) / reps;
    printf("attn_decode T=%-6zu D=128 16q/1kv 1 thread  %8.1f us  %6.1f GB/s KV  %7.1f GFLOP/s\n", T, dt * 1e6,
           4.0 * T * D / dt / 1e9, 4.0 * 16 * T * D / dt / 1e9);
    free(Kc); free(Vc); free(q); free(o); free(sc);
}
static void bench_ssm(int nth) {
    size_t H = 128, P = 64, S = 128, G = 8, NL = 40;   // 40 layers of state => DRAM stream
    float *h = calloc(NL * H * P * S, 4), *x = malloc(H * P * 4), *B = malloc(G * S * 4), *C = malloc(G * S * 4), *y = malloc(H * P * 4);
    float dt[128], A[128], D[128];
    for (size_t i = 0; i < H * P; i++) x[i] = frnd();
    for (size_t i = 0; i < G * S; i++) { B[i] = frnd(); C[i] = frnd(); }
    for (size_t i = 0; i < H; i++) { dt[i] = 0.01f; A[i] = -1; D[i] = 1; }
    nm5_pool_init(nth);
    int reps = 10; double t0 = 0;
    for (int r = -1; r < reps; r++) {
        if (r == 0) t0 = now();
        for (size_t l = 0; l < NL; l++) nm5_ssm_step_f32(h + l * H * P * S, x, B, C, dt, A, D, y, H, P, S, G);
    }
    double ts = now() - t0;
    printf("ssm_step   40 layers x 4 MiB state threads=%2d  %7.1f GB/s (r+w)  %7.1f us/layer\n", nth,
           8.0 * H * P * S * NL * reps / ts / 1e9, ts / reps / NL * 1e6);
    free(h); free(x); free(B); free(C); free(y);
}

int main(int argc, char **argv) {
    setvbuf(stdout, 0, _IONBF, 0);
    if (argc > 1) only = argv[1];
    int ths[] = {1, 2, 4, 6, 8, 12, 16, 18};
    for (unsigned t = 0; t < 8; t++) if (want("gemv_nvfp4")) bench_gemv(ths[t], 0);
    for (unsigned t = 0; t < 8; t++) if (want("gemv_fp8")) bench_gemv(ths[t], 1);
    for (unsigned t = 0; t < 8; t++) if (want("gemv_bf16")) bench_gemv(ths[t], 2);
    for (unsigned t = 0; t < 8; t++) if (want("moe")) bench_moe(ths[t]);
    for (unsigned t = 0; t < 8; t++) if (want("ssm")) bench_ssm(ths[t]);
    int gth[] = {1, 2, 3, 6, 12, 18};
    for (int k = 0; k < 3; k++) {
        static const char *nm[] = {"gemm_f32", "gemm_bf16", "gemm_nvfp4"};
        for (unsigned t = 0; t < 6; t++) if (want(nm[k])) bench_gemm(gth[t], k);
    }
    if (want("attn")) { bench_attn(1024); bench_attn(8192); bench_attn(65536); }
    return 0;
}
