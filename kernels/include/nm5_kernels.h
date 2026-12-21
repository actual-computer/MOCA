// nm5 kernel C ABI (role B). All kernels are hand-written ARM64 assembly (kernels/*.S).
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// ---- probes (bw.S) ----
uint64_t nm5_sme_svl_bytes(void);
void nm5_neon_read(const void *p, size_t bytes);   // bytes % 256 == 0
void nm5_sme_read(const void *p, size_t bytes);    // bytes % (8*SVL) == 0
void nm5_sme_fmopa_f32(uint64_t iters);
void nm5_sme_bfmopa(uint64_t iters);
void nm5_sme_smopa_i8(uint64_t iters);
void nm5_ssve_sdot(uint64_t iters);
void nm5_sme_za_sdot(uint64_t iters);
void nm5_neon_sdot(uint64_t iters);
void nm5_neon_fmla(uint64_t iters);

// ---- decode GEMV on D's nvfp4_t16x64 layout (gemv_nvfp4.S) ----
// W: `ntiles` consecutive 16-row tiles; each tile = K/64 chunks of 576 B
//    (512 B nibbles row-major 32 B/row, low nibble = even k; then 64 B e4m3 scales [16 rows][4 groups]).
// xq: activations quantised by nm5_quant_act_q8 (permuted int8, K bytes), xs: K/64 fp32 scales.
// y[16*ntiles] = gscale * W·x     (overwrites y). K % 64 == 0.
void nm5_gemv_nvfp4_t16(const uint8_t *W, const int8_t *xq, const float *xs, float gscale,
                        float *y, size_t ntiles, size_t K);
// Activation quantiser for the GEMV: per 64-block symmetric int8, permuted
// [x0,x2..x30 | x1,x3..x31 | x32,x34..x62 | x33..x63]. (C, kernels/quant_act.c; O(K), off the hot path)
void nm5_quant_act_q8(const float *x, int8_t *xq, float *xs, size_t K);

// ---- prefill GEMM microkernels (gemm_sme.S) ----
// C[32x32] (row-major, ldc floats) = sum_k A[:,k] B[k,:]
// f32: Ap = K x 32 floats (k-major), Bp = K x 32 floats.
void nm5_sgemm_sme_32x32(const float *Ap, const float *Bp, float *C, size_t K, size_t ldc);
// bf16: Ap = (K/2) x 32 x 2 bf16 (pairs of k interleaved per row), Bp likewise; K % 2 == 0.
void nm5_bfgemm_sme_32x32(const uint16_t *Ap, const uint16_t *Bp, float *C, size_t K, size_t ldc);

// ---- elementwise (ops.S) ----
void nm5_rmsnorm_f32(const float *x, const float *w, float *y, size_t n, float eps); // n % 16 == 0

#ifdef __cplusplus
}
#endif
