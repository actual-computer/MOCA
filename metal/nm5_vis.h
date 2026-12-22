// Vision-tower GPU ops (nm5_vis.m). Call nm5_mtl_init first (shares its device and pointer regions).
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
int nm5_vis_init(void);
void nm5_vis_begin(void);
void nm5_vis_flush(void);
double nm5_vis_end(void);   // commit + wait, returns GPU ms of the last command buffer
// C[M,N] f32 = A[M,K] (f32, or half if ah) * W[N,K]^T (bf16)
void nm5_vis_gemm(const void *A, int ah, int M, int K, const void *W, int N, float *C);
// v = act(y + b) (act 0 none, 1 gelu-erf, 2 relu^2); x ? x += v : y = v; yh ? yh = half(v)
void nm5_vis_bias_act(float *y, const float *b, float *x, uint16_t *yh, int M, int N, int act);
void nm5_vis_norm(const float *x, const float *w, const float *b, void *y, int oh, int rows, int n, int rms, float eps);
void nm5_vis_attn(const float *qkv, const float *bias, int T, int C, int NH, int qh, int ph,
                  void *Qb, void *Kb, void *Vb, float *S, uint16_t *Ph, float *Oh, float *att);
void nm5_vis_set_layer(int L);   // layer index for per-layer attention precision (NM5_VIS_ATTMASK)
void nm5_vis_shuffle(const float *f, float *ps, int rows, int cols, int C);
#ifdef __cplusplus
}
#endif
