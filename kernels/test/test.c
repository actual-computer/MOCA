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
    nm5_gemv_nvfp4_t16(W, xq, xs, g, y, ntiles, K);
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

int main(void) {
    test_gemv(1, 64); test_gemv(2, 256); test_gemv(5, 4096); test_gemv(64, 2688);
    test_rmsnorm(16); test_rmsnorm(4096);
    test_sgemm(2, 0); test_sgemm(64, 0); test_sgemm(1000, 0);
    test_sgemm(2, 1); test_sgemm(64, 1); test_sgemm(1000, 1);
    printf("%s (%d failures)\n", fails ? "FAILED" : "ALL PASS", fails);
    return fails != 0;
}
