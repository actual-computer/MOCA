// Adapters from B's assembly kernels (kernels/include/nm5_kernels.h) to the engine gemm_fn ABI.
// Swapped in one at a time; each is accuracy-checked by test/test_tiny.c against HF golden logits.
#include "engine.h"
#include "nm5_kernels.h"
#include <stdlib.h>
#include <string.h>

#define HAVE_ASM_KERNELS 1

// NVFP4 decode GEMV (NEON sdot on int8-quantised activations, per-64 scales). For M>1 rows it is
// simply repeated per row: prefill is better served by a GEMM, see ARCH.md "kernel swap status".
static void asm_nvfp4(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
  (void)N;
  int8_t xq[K]; float xs[K / 64];
  size_t tile_bytes = (size_t)(K / 64) * 576;
  for (int m = 0; m < M; m++) {
    nm5_quant_act_q8(x + (size_t)m * K, xq, xs, K);
    nm5_gemv_nvfp4_t16(W + (size_t)(n0 / 16) * tile_bytes, xq, xs, sc, y + (size_t)m * ldy + n0, (size_t)(n1 - n0) / 16, K, 0);
  }
}

#ifdef HAVE_ASM_FP8
// FP8 per-tensor GEMV (fp16 activations). N % 4 == 0, K % 32 == 0 else falls back to NEON C.
static gemm_fn neon_fp8_fallback;
static void asm_fp8(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
  if (K % 32 || (n1 - n0) % 4) { neon_fp8_fallback(W, N, K, sc, x, M, y, ldy, n0, n1); return; }
  uint16_t xh[K];
  for (int m = 0; m < M; m++) {
    const float *xm = x + (size_t)m * K;
    for (int k = 0; k < K; k++) { __fp16 h = (__fp16)xm[k]; memcpy(&xh[k], &h, 2); }
    nm5_gemv_fp8(W + (size_t)n0 * K, xh, sc, y + (size_t)m * ldy + n0, (size_t)(n1 - n0), K, 0);
  }
}
#endif

int kernels_asm_init(void) {
  kernels_neon_init();
  KS.nvfp4 = asm_nvfp4;
#ifdef HAVE_ASM_FP8
  neon_fp8_fallback = KS.fp8; KS.fp8 = asm_fp8;
#endif
  KS.name = "asm";
  return 1;
}
