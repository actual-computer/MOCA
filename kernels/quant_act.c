// Activation quantiser for nm5_gemv_nvfp4_t16 (O(K) per token; not a hot loop).
#include <math.h>
#include "nm5_kernels.h"
void nm5_quant_act_q8(const float *x, int8_t *xq, float *xs, size_t K) {
    for (size_t c = 0; c < K / 64; c++) {
        const float *v = x + 64 * c;
        float m = 0.f;
        for (int i = 0; i < 64; i++) m = fmaxf(m, fabsf(v[i]));
        float s = m / 127.f, inv = m > 0.f ? 127.f / m : 0.f;
        xs[c] = s;
        int8_t *o = xq + 64 * c;
        for (int h = 0; h < 2; h++)          // halves of 32
            for (int p = 0; p < 16; p++) {
                o[32 * h + p]      = (int8_t)lrintf(v[32 * h + 2 * p] * inv);
                o[32 * h + 16 + p] = (int8_t)lrintf(v[32 * h + 2 * p + 1] * inv);
            }
    }
}
