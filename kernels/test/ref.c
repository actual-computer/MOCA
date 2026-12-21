// Scalar C references for every kernel.
#include <math.h>
#include "ref.h"
float nm5_ref_e2m1(unsigned n) {
    static const float t[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    return (n & 8) ? -t[n & 7] : t[n & 7];
}
float nm5_ref_e4m3(uint8_t b) {
    int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6);
    return s ? -v : v;
}
void nm5_ref_gemv_nvfp4_t16(const uint8_t *W, const float *x, float g, float *y, size_t ntiles, size_t K) {
    size_t nc = K / 64;
    for (size_t t = 0; t < ntiles; t++)
        for (int r = 0; r < 16; r++) {
            double acc = 0;
            for (size_t c = 0; c < nc; c++) {
                const uint8_t *ch = W + (t * nc + c) * 576;
                for (int k = 0; k < 64; k++) {
                    uint8_t b = ch[32 * r + k / 2];
                    unsigned nib = (k & 1) ? b >> 4 : b & 15;
                    acc += (double)nm5_ref_e2m1(nib) * nm5_ref_e4m3(ch[512 + 4 * r + k / 16]) * x[64 * c + k];
                }
            }
            y[16 * t + r] = (float)(acc * g);
        }
}
void nm5_ref_dequant_act(const int8_t *xq, const float *xs, float *x, size_t K) {
    for (size_t c = 0; c < K / 64; c++)
        for (int h = 0; h < 2; h++)
            for (int p = 0; p < 16; p++) {
                x[64 * c + 32 * h + 2 * p]     = xq[64 * c + 32 * h + p] * xs[c];
                x[64 * c + 32 * h + 2 * p + 1] = xq[64 * c + 32 * h + 16 + p] * xs[c];
            }
}
void nm5_ref_rmsnorm(const float *x, const float *w, float *y, size_t n, float eps) {
    double s = 0;
    for (size_t i = 0; i < n; i++) s += (double)x[i] * x[i];
    float r = 1.f / sqrtf((float)(s / n) + eps);
    for (size_t i = 0; i < n; i++) y[i] = x[i] * r * w[i];
}
