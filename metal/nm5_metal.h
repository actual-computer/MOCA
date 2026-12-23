// nemotron-m5 Metal host shim (role G). Plain C API over Metal for the C engine.
// Model: one command buffer per token (nm5_mtl_begin ... nm5_mtl_end), every op is a dispatch on one
// serial compute encoder (ordered, no per-op CPU sync). Pointers passed to ops must lie inside a region
// registered with nm5_mtl_wrap (zero-copy newBufferWithBytesNoCopy over the model mmap) or returned by
// nm5_mtl_alloc (shared scratch, CPU-visible). The shim resolves pointer -> (MTLBuffer, offset).
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

int nm5_mtl_init(const char *metallib);          // 0 ok
int nm5_mtl_wrap(void *base, size_t len);         // page-aligned base (mmap); 0 ok. Chunks large maps.
void *nm5_mtl_alloc(size_t bytes);                // shared storage, page aligned, zeroed
void nm5_mtl_begin(void);
void nm5_mtl_end(void);                            // commit + wait; returns after the GPU finished
double nm5_mtl_last_gpu_ms(void);                  // GPUEndTime - GPUStartTime of last end()
const char *nm5_mtl_device_name(void);

enum { NM5_RELU2 = 1, NM5_HALF_OUT = 2, NM5_ACCUM = 4 };
// y (or yh if NM5_HALF_OUT) = scale * W x ; W nvfp4_t16x64 [N,K], x half [K]
void nm5_mtl_nvfp4(const void *W, int N, int K, float scale, const uint16_t *xh, void *y, int flags);
// routed MoE (latent): for j<k: h_j = relu2(c_up_j * Wup_j x) (half, [k][I]); y (+)= sum_j c_dn_j Wdn_j h_j
// up[j]/dn[j] point at each selected expert's packed tensors. hbuf: half scratch [k*I].
void nm5_mtl_moe(const void *const *up, const void *const *dn, const float *c_up, const float *c_dn, int k,
                 int I, int L, const uint16_t *xh, uint16_t *hbuf, float *y, int flags);
// router-driven MoE without CPU sync: idx/wt from nm5_mtl_router; tab[e] = {up, down} byte offsets from
// wbase ([wbase, wbase+wspan) must lie inside one wrapped region);
// gs[e] = {up global scale, down global scale}.
void nm5_mtl_moe_gpu(const void *wbase, size_t wspan, const uint64_t *tab, const float *gs, int E,
                     const uint32_t *idx, const float *wt, int k, int I, int L,
                     const uint16_t *xh, uint16_t *hbuf, float *y, int flags);
void nm5_mtl_stats(int *dispatches, int *barriers);
void nm5_mtl_fp8(const void *W, int N, int K, float scale, const uint16_t *xh, void *y, int flags);
void nm5_mtl_bf16(const void *W, int N, int K, float scale, const uint16_t *xh, void *y, int flags);
void nm5_mtl_rmsnorm_h(const float *x, const float *w, uint16_t *out, int n, float eps);
void nm5_mtl_group_rmsnorm_h(const float *y, const float *w, uint16_t *out, int n, int gs, float eps);
void nm5_mtl_mamba_conv(const float *zx, float *cst, const float *cw, const float *cb, float *xbc,
                        const float *dtb, float *dts, int MI, int CD, int NH);
void nm5_mtl_mamba_ssm(float *S, const float *xbc, const float *dts, const float *A, const float *D,
                       const float *z, float *y, int NH, int HD, int NS, int G);
void nm5_mtl_router(const float *logit, const float *bias, uint32_t *idx, float *wt, int E, int k,
                    float scale, int norm);
void nm5_mtl_kv_append(const float *k, const float *v, uint16_t *Kc, uint16_t *Vc, int nkv, int t, int ctx);
void nm5_mtl_attn(const float *q, const uint16_t *Kc, const uint16_t *Vc, uint16_t *out, int nq, int nkv,
                  int T, int ctx);
void nm5_mtl_f32_to_h(const float *x, uint16_t *y, int n);
void nm5_mtl_add(float *x, const float *y, int n);

// ---- phase 3 (multi-row, pipelining) ----
void *nm5_mtl_commit(void);                         // end encoding + commit; returns handle for wait
void nm5_mtl_wait(void *cmdbuf);
void nm5_mtl_counters(double *c4);                  // commits, waits, GPU idle gap ms, GPU busy ms
void nm5_mtl_counters_reset(void);
void nm5_mtl_touch(const void *base, size_t len);   // GPU-touch every 16 KiB page (residency warm-up)
void *nm5_mtl_close(void);                          // end encoding, do not commit yet
void nm5_mtl_submit(void *cmdbuf);                  // commit a closed command buffer
void nm5_mtl_drop(void *cmdbuf);                    // discard a closed, uncommitted command buffer
// fmt: 1 nvfp4_t16x64, 2 fp8 e4m3, 3 bf16 (engine tfmt). M rows: x half [M][ldx], y [M][ldy].
void nm5_mtl_gemv(int fmt, const void *W, int N, int K, float scale, int M, const uint16_t *xh, int ldx,
                  void *y, int ldy, int flags);
void nm5_mtl_bf16_xf(const void *W, int N, int K, float scale, int M, const float *x, int ldx, float *y, int ldy, int flags);
void nm5_mtl_moe_rows(const void *wbase, size_t wspan, const uint64_t *tab, const float *gs, int E,
                      const uint32_t *idx, const float *wt, int k, int I, int L, int T,
                      const uint16_t *xh, uint16_t *hbuf, float *y, int flags);
void nm5_mtl_rmsnorm_rows(const float *x, int ldx, const float *w, void *out, int ldo, int n, int rows, float eps, int f32out);
void nm5_mtl_group_rmsnorm_rows(const float *y, const float *w, uint16_t *out, int n, int gs, int rows, float eps);
void nm5_mtl_embed(const void *E, size_t ebytes, const uint32_t *tok, float *x, int H, int rows);
void nm5_mtl_argmax(const float *lg, uint32_t *out, int V, int rows);
void nm5_mtl_mamba_conv_rows(const float *zx, int IP, const float *cin, float *cout, float *cck, int ck, float *cck2, int ck2,
                             const float *cw, const float *cb, float *xbc, const float *dtb, float *dts,
                             int MI, int CD, int NH, int T);
void nm5_mtl_mamba_ssm_rows(const float *Sin, float *Sout, float *Sck, int ck, float *Sck2, int ck2, const float *xbc, const float *dts,
                            const float *A, const float *D, const float *zx, int IP, float *y,
                            int NH, int HD, int G, int CD, int T);
void nm5_mtl_kv_append_rows(const float *k, const float *v, uint16_t *Kc, uint16_t *Vc, int nkv, int t0, int rows, int ctx);
void nm5_mtl_attn_rows(const float *qv, const uint16_t *Kc, const uint16_t *Vc, uint16_t *out, int nq, int nkv,
                       int T0, int rows, int ctx, float *part);

// ---- phase 5: tensor-op prefill (tops.metal) ----
int nm5_mtl_tops_ok(void);
const uint32_t *nm5_mtl_moe_counts(void);
int nm5_mtl_attn_prefill(const float *qv, const uint16_t *Kc, const uint16_t *Vc, uint16_t *out, int nq, int nkv, int base, int rows, int ctx);
// returns 1 if handled by the tensor-op GEMM (M >= NM5_GEMM_MIN, default 32); fmt 4 = bf16 weights, f32 A
int nm5_mtl_gemm_rows(int fmt, const void *W, int N, int K, float scale, int M, const void *A, int ldx, void *y, int ldy, int flags);
void nm5_mtl_router_rows(const float *logit, const float *bias, uint32_t *idx, float *wt, int E, int k, float scale, int norm, int T);
void nm5_mtl_moe_grouped(const void *wbase, size_t wspan, const uint64_t *tab, const float *gs, int E,
                         const uint32_t *idx, const float *wt, int k, int I, int L, int T, const uint16_t *xh, float *y);
// ---- decode (G): MTP draft argmax via an NVFP4 shortlist of the fp8 lm_head, exact fp8 rescore ----
void nm5_mtl_draft_head(const void *Wq, float qscale, const void *W8, float scale8, int V, int K, int rows,
                        const uint16_t *xh, int ldx, float *approx, uint32_t *out);
#ifdef __cplusplus
}
#endif
