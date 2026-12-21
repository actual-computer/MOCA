// Adapters from B's assembly kernels (kernels/include/nm5_kernels.h) to the engine gemm_fn ABI.
// Swapped in one at a time; each is accuracy-checked by test/test_tiny.c against HF golden logits.
#include "engine.h"
#include "nm5_kernels.h"
#include <stdlib.h>
#include <string.h>

#define HAVE_ASM_KERNELS 1
int kernels_asm_init_variant_raw(const char *v);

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

// Variants (--kernels): asm = all of B's GEMVs (int8-activation nvfp4, fp16-act fp8, bf16-act bf16);
// asm-fp = fp8 + bf16 asm, nvfp4 stays exact NEON; asm-fp8 = only fp8 asm.
// M>1 (prefill, T=2 speculative verify): B's GEMVs re-read the weights per row; the NEON row kernels
// block 4 rows per weight tile (one weight pass), so route M>1 there. NM5_ASM_M1ONLY=1 enables (spec p07: 4.0 vs 7.7 tok/s, so off by default).
static gemm_fn nv_nvfp4, nv_fp8, nv_bf16, a_nvfp4, a_fp8, a_bf16;
static void h_nvfp4(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) { (M > 1 ? nv_nvfp4 : a_nvfp4)(W, N, K, sc, x, M, y, ldy, n0, n1); }
static void h_fp8(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) { (M > 1 ? nv_fp8 : a_fp8)(W, N, K, sc, x, M, y, ldy, n0, n1); }
static void h_bf16(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) { (M > 1 ? nv_bf16 : a_bf16)(W, N, K, sc, x, M, y, ldy, n0, n1); }
int kernels_asm_init_variant(const char *v) {
  int r = kernels_asm_init_variant_raw(v);
  const char *e = getenv("NM5_ASM_M1ONLY");
  if (!e || strcmp(e, "1")) return r;   // opt-in: measured slower on real weights (NEON nvfp4 70 GB/s)
  kernel_set a = KS; kernels_neon_init(); nv_nvfp4 = KS.nvfp4; nv_fp8 = KS.fp8; nv_bf16 = KS.bf16;
  a_nvfp4 = a.nvfp4; a_fp8 = a.fp8; a_bf16 = a.bf16; KS = a;
  if (a.nvfp4 != nv_nvfp4) KS.nvfp4 = h_nvfp4;
  if (a.fp8 != nv_fp8) KS.fp8 = h_fp8;
  if (a.bf16 != nv_bf16) KS.bf16 = h_bf16;
  return r;
}
int kernels_asm_init_variant_raw(const char *v) {
  kernels_neon_init();
  // asm-nf8 = nvfp4 + fp8 asm (bf16 exact NEON)
  if (!strcmp(v, "asm") || !strcmp(v, "asm-nvfp4") || !strcmp(v, "asm-nf8")) KS.nvfp4 = asm_nvfp4;
  if (strcmp(v, "asm-nvfp4")) KS.fp8 = nm5_ks_fp8;
  if (!strcmp(v, "asm") || !strcmp(v, "asm-fp")) KS.bf16 = nm5_ks_bf16;
  KS.name = v;
  return 1;
}
int kernels_asm_init(void) { return kernels_asm_init_variant("asm"); }
