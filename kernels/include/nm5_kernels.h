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
// acc != 0: y += result (used by the fused MoE down-projection accumulation).
void nm5_gemv_nvfp4_t16(const uint8_t *W, const int8_t *xq, const float *xs, float gscale,
                        float *y, size_t ntiles, size_t K, int acc);

// ---- decode GEMV, FP8 E4M3 row-major [N,K], per-tensor scale (gemv_fp8.S) ----
// xh: fp16 activations (nm5_f32_to_f16). y[n] (+)= scale * W[n,:]·x.  N % 4 == 0, K % 32 == 0.
void nm5_gemv_fp8(const uint8_t *W, const uint16_t *xh, float scale, float *y, size_t N, size_t K, int acc);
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
void nm5_f32_to_f16(const float *x, uint16_t *h, size_t n);   // n % 16 == 0
void nm5_relu2_f32(const float *x, float *y, size_t n);       // max(x,0)^2, n % 16 == 0
void nm5_scale_f32(float *x, float s, size_t n);              // n % 16 == 0
void nm5_softmax_f32(float *x, size_t n);                     // in place, n % 4 == 0
void nm5_silu_f32(const float *x, float *y, size_t n);        // n % 4 == 0
// Mamba2 gated RMSNorm: g = x*silu(z), per group of gs: y = g*rsqrt(mean(g^2)+eps)*w
void nm5_rmsnorm_gated_f32(const float *x, const float *z, const float *w, float *y, size_t n, size_t gs, float eps);

// ---- Mamba-2 decode step (ssm.S + nm5_mt.c) ----
// one head: h[p,:] = da*h[p,:] + dt*x[p]*B; y[p] = h[p,:].C + D*x[p]   (S % 16 == 0)
void nm5_ssm_head_f32(float *h, const float *x, const float *B, const float *C, float da, float dt, float D,
                      float *y, size_t P, size_t S);
// all heads (threaded): h [H][P][S], x/y [H][P], B/C [G][S], dt (post softplus/clamp), A = -exp(A_log), D [H]
void nm5_ssm_step_f32(float *h, const float *x, const float *B, const float *C, const float *dt, const float *A,
                      const float *D, float *y, size_t H, size_t P, size_t S, size_t G);

// ---- attention on SME (attn_sme.S + nm5_mt.c); one kv head x 16 query rows ----
// K cache [T/16][D/2][16][2] fp16, V cache [T/2][D][2] fp16 (zero-initialise; pad to T%16).
// scores transposed St[T][16]; softmax_pack writes unnormalised fp16 P pairs + inv_sum[16]
void nm5_attn_scores_sme(const uint16_t *Qp, const uint16_t *Kc, size_t T, size_t D, float *St);
void nm5_attn_softmax_pack(float *St, size_t T, uint16_t *Pp, float *inv_sum);
void nm5_attn_pv_sme(const uint16_t *Pp, const uint16_t *Vc, size_t T, size_t D, float *O);
void nm5_kv_append_f16(uint16_t *Kc, uint16_t *Vc, size_t t, const float *k, const float *v, size_t D);
size_t nm5_attn_scratch_floats(size_t T);
// q [16][D] fp32 (16 query heads sharing this kv head), out [16][D]. D % 64 == 0.
void nm5_attn_decode_f16(const float *q, const uint16_t *Kc, const uint16_t *Vc, size_t T, size_t D, float scale,
                         float *scratch, float *out);

// ---- decode GEMV, BF16 row-major [N,K] (gemv_bf16.S); xb from nm5_f32_to_bf16. N%4, K%32 ----
void nm5_gemv_bf16(const uint16_t *W, const uint16_t *xb, float scale, float *y, size_t N, size_t K, int acc);
void nm5_f32_to_bf16(const float *x, uint16_t *b, size_t n);   // RNE, n % 16 == 0

// ---- adapters matching engine/engine.h gemm_fn (single-threaded over [n0,n1)); K % 64, n0,n1 % 16 ----
void nm5_ks_nvfp4(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1);
void nm5_ks_fp8(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1);
void nm5_ks_bf16(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1);

// ---- thread pool + multi-threaded drivers (nm5_mt.c) ----
typedef void (*nm5_task_fn)(void *ctx, size_t i0, size_t i1, int tid);
void nm5_pool_init(int nthreads);            // caller thread counts as one; idempotent
int nm5_pool_size(void);
void nm5_parallel_for(nm5_task_fn fn, void *ctx, size_t n, size_t grain);
// x fp32; quantisation/conversion of x happens inside. N % 16 (nvfp4) / N % 4 (fp8).
void nm5_mt_gemv_nvfp4(const uint8_t *W, const float *x, float gscale, float *y, size_t N, size_t K);
void nm5_mt_gemv_fp8(const uint8_t *W, const float *x, float scale, float *y, size_t N, size_t K);
void nm5_mt_gemv_bf16(const uint16_t *W, const float *x, float scale, float *y, size_t N, size_t K);
// Routed MoE (relu2 experts, nvfp4): y = sum_j w[j] * down_j(relu2(up_j x)); gu/gd = global scales.
// up_j: [I,L] tiles, down_j: [L,I] tiles. L,I % 64 == 0.
void nm5_mt_moe_nvfp4(int topk, const uint8_t *const *up, const float *gu, const uint8_t *const *dn,
                      const float *gd, const float *w, const float *x, float *y, size_t L, size_t I);
// Prefill: C[M,N] = A[M,K] . B[N,K]^T on SME (bf=1: bf16 inputs, fp32 accumulate). M,N % 32 == 0.
void nm5_mt_gemm_f32(const float *A, const float *B, float *C, size_t M, size_t N, size_t K, int bf);
// Prefill with nvfp4 weights: C[M, ldc] = gscale * A . W^T, N % 32 == 0, M % 32 == 0.
void nm5_mt_gemm_nvfp4(const uint8_t *W, const float *A, float gscale, float *C, size_t M, size_t N, size_t K, size_t ldc);
void nm5_dequant_nvfp4_panel_bf16(const uint8_t *W2, size_t K, uint16_t *P);

#ifdef __cplusplus
}
#endif
