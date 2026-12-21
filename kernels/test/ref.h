#pragma once
#include <stddef.h>
#include <stdint.h>
float nm5_ref_e2m1(unsigned nib);
float nm5_ref_e4m3(uint8_t b);
// y = gscale * W x, W in nvfp4_t16x64 (ntiles x 16 rows), x fp32 [K]
void nm5_ref_gemv_nvfp4_t16(const uint8_t *W, const float *x, float gscale, float *y, size_t ntiles, size_t K);
// x reconstructed from the quantised activations (undo permutation)
void nm5_ref_dequant_act(const int8_t *xq, const float *xs, float *x, size_t K);
void nm5_ref_rmsnorm(const float *x, const float *w, float *y, size_t n, float eps);
