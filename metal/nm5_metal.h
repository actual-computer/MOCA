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

#ifdef __cplusplus
}
#endif
