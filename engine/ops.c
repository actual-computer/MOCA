// Reference (scalar) and NEON kernels + threaded linear dispatch.
#include "engine.h"
#include <arm_neon.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <sys/time.h>

int g_threads = 0;
// Spinning pthread pool: decode issues ~1000 parallel loops per token, so wake-up latency matters
// more than idle CPU. Workers spin (yield) for a while, then sleep on a condvar.
#include <pthread.h>
#include <stdatomic.h>
static struct {
  int n; pthread_t th[64]; pthread_mutex_t m; pthread_cond_t c;
  _Atomic uint64_t gen; _Atomic size_t next; _Atomic int done; size_t total;
  void (^fn)(size_t);
} PP = {.m = PTHREAD_MUTEX_INITIALIZER, .c = PTHREAD_COND_INITIALIZER};
static _Thread_local int in_par;
static void pp_run(void) {
  in_par = 1;
  for (;;) { size_t i = atomic_fetch_add_explicit(&PP.next, 1, memory_order_relaxed); if (i >= PP.total) break; PP.fn(i); }
  in_par = 0;
}
static void *pp_worker(void *arg) {
  (void)arg; uint64_t seen = 0;
  for (;;) {
    uint64_t g; int spins = 0;
    while ((g = atomic_load_explicit(&PP.gen, memory_order_acquire)) == seen) {
      if (++spins < 100000) { __asm__ volatile("yield"); continue; }
      pthread_mutex_lock(&PP.m);
      while (atomic_load(&PP.gen) == seen) pthread_cond_wait(&PP.c, &PP.m);
      pthread_mutex_unlock(&PP.m);
    }
    seen = g; pp_run(); atomic_fetch_add_explicit(&PP.done, 1, memory_order_release);
  }
  return NULL;
}
void par_for(size_t n, void (^fn)(size_t i)) {
  if (n == 0) return;
  if (n == 1 || in_par) { for (size_t i = 0; i < n; i++) fn(i); return; }
  if (!PP.n) {
    PP.n = (g_threads > 0 ? g_threads : 8) - 1; if (PP.n > 64) PP.n = 64;
    for (int i = 0; i < PP.n; i++) pthread_create(&PP.th[i], NULL, pp_worker, NULL);
  }
  PP.fn = fn; PP.total = n; atomic_store(&PP.next, 0); atomic_store(&PP.done, 0);
  pthread_mutex_lock(&PP.m); atomic_fetch_add_explicit(&PP.gen, 1, memory_order_release); pthread_cond_broadcast(&PP.c); pthread_mutex_unlock(&PP.m);
  pp_run();
  while (atomic_load_explicit(&PP.done, memory_order_acquire) < PP.n) __asm__ volatile("yield");
}
kernel_set KS;

double now_s(void) { struct timeval t; gettimeofday(&t, 0); return t.tv_sec + t.tv_usec * 1e-6; }

float bf16f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }

static float E4M3[256];
static const float FP4[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
static void init_luts(void) {
  for (int b = 0; b < 256; b++) {
    int s = b & 0x80, e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? ldexpf(m / 8.f, -6) : ldexpf(1 + m / 8.f, e - 7);
    if (e == 15 && m == 7) v = NAN;
    E4M3[b] = s ? -v : v;
  }
}

// ---------- reference kernels ----------
static void ref_nvfp4(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
  int kt = K / 64; (void)N;
  float acc[16];
  for (int t = n0 / 16; t < n1 / 16; t++) {
    for (int m = 0; m < M; m++) {
      memset(acc, 0, sizeof acc);
      const float *xm = x + (size_t)m * K;
      for (int k = 0; k < kt; k++) {
        const uint8_t *tile = W + ((size_t)t * kt + k) * 576, *scl = tile + 512;
        const float *xk = xm + k * 64;
        for (int r = 0; r < 16; r++) {
          const uint8_t *row = tile + r * 32;
          for (int g = 0; g < 4; g++) {
            float p = 0;
            for (int j = 0; j < 8; j++) {
              uint8_t b = row[g * 8 + j];
              p += FP4[b & 15] * xk[g * 16 + 2 * j] + FP4[b >> 4] * xk[g * 16 + 2 * j + 1];
            }
            acc[r] += p * E4M3[scl[r * 4 + g]];
          }
        }
      }
      for (int r = 0; r < 16; r++) y[(size_t)m * ldy + t * 16 + r] = acc[r] * sc;
    }
  }
}

static void ref_fp8(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
  (void)N;
  for (int n = n0; n < n1; n++) {
    const uint8_t *w = W + (size_t)n * K;
    for (int m = 0; m < M; m++) {
      const float *xm = x + (size_t)m * K; float a = 0;
      for (int k = 0; k < K; k++) a += E4M3[w[k]] * xm[k];
      y[(size_t)m * ldy + n] = a * sc;
    }
  }
}

static void ref_bf16(const uint8_t *W8, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
  (void)N; const uint16_t *W = (const uint16_t *)W8;
  for (int n = n0; n < n1; n++) {
    const uint16_t *w = W + (size_t)n * K;
    for (int m = 0; m < M; m++) {
      const float *xm = x + (size_t)m * K; float a = 0;
      for (int k = 0; k < K; k++) a += bf16f(w[k]) * xm[k];
      y[(size_t)m * ldy + n] = a * sc;
    }
  }
}

static void ref_f32(const uint8_t *W8, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
  (void)N; const float *W = (const float *)W8;
  for (int n = n0; n < n1; n++)
    for (int m = 0; m < M; m++) {
      const float *xm = x + (size_t)m * K, *w = W + (size_t)n * K; float a = 0;
      for (int k = 0; k < K; k++) a += w[k] * xm[k];
      y[(size_t)m * ldy + n] = a * sc;
    }
}

// ---------- NEON kernels (correctness-first baseline; B's SME2 asm replaces these) ----------
static inline float hsum(float32x4_t a) { return vaddvq_f32(a); }

static void neon_nvfp4(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
  (void)N; int kt = K / 64;
  static const int8_t lut2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};  // 2*fp4
  const int8x16_t L = vld1q_s8(lut2);
  for (int t = n0 / 16; t < n1 / 16; t++) {
    for (int m0 = 0; m0 < M; m0 += 4) {
      int mb = M - m0 < 4 ? M - m0 : 4;
      float32x4_t acc[4][16];
      for (int a = 0; a < mb; a++) for (int r = 0; r < 16; r++) acc[a][r] = vdupq_n_f32(0);
      for (int k = 0; k < kt; k++) {
        const uint8_t *tile = W + ((size_t)t * kt + k) * 576, *scl = tile + 512;
        for (int r = 0; r < 16; r++) {
          const uint8_t *row = tile + r * 32;
          for (int g = 0; g < 4; g++) {
            uint8x8_t b = vld1_u8(row + g * 8);
            uint8x8_t lo = vand_u8(b, vdup_n_u8(15)), hi = vshr_n_u8(b, 4);
            uint8x16_t idx = vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi));
            int8x16_t q = vqtbl1q_s8(L, idx);
            int16x8_t q0 = vmovl_s8(vget_low_s8(q)), q1 = vmovl_s8(vget_high_s8(q));
            float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))), w1 = vcvtq_f32_s32(vmovl_high_s16(q0));
            float32x4_t w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))), w3 = vcvtq_f32_s32(vmovl_high_s16(q1));
            float s = E4M3[scl[r * 4 + g]] * 0.5f;
            w0 = vmulq_n_f32(w0, s); w1 = vmulq_n_f32(w1, s); w2 = vmulq_n_f32(w2, s); w3 = vmulq_n_f32(w3, s);
            for (int a = 0; a < mb; a++) {
              const float *xk = x + (size_t)(m0 + a) * K + k * 64 + g * 16;
              float32x4_t v = acc[a][r];
              v = vfmaq_f32(v, w0, vld1q_f32(xk)); v = vfmaq_f32(v, w1, vld1q_f32(xk + 4));
              v = vfmaq_f32(v, w2, vld1q_f32(xk + 8)); v = vfmaq_f32(v, w3, vld1q_f32(xk + 12));
              acc[a][r] = v;
            }
          }
        }
      }
      for (int a = 0; a < mb; a++)
        for (int r = 0; r < 16; r++) y[(size_t)(m0 + a) * ldy + t * 16 + r] = hsum(acc[a][r]) * sc;
    }
  }
}

// e4m3 -> fp16 is a pure bit move: h = sign<<15 | (b&0x7f)<<7, value(h) = value(b) * 2^-8
// (subnormals included). The 2^8 is folded into the output scale. 4 rows share each x load.
static inline void fp8x16_f32(uint8x16_t b, float32x4_t f[4]) {
  uint16x8_t lo = vshll_n_u8(vget_low_u8(b), 7), hi = vshll_high_n_u8(b, 7);
  const uint16x8_t sm = vdupq_n_u16(0x4000), mm = vdupq_n_u16(0x3f80);
  lo = vorrq_u16(vandq_u16(lo, mm), vshlq_n_u16(vandq_u16(lo, sm), 1));
  hi = vorrq_u16(vandq_u16(hi, mm), vshlq_n_u16(vandq_u16(hi, sm), 1));
  float16x8_t hl = vreinterpretq_f16_u16(lo), hh = vreinterpretq_f16_u16(hi);
  f[0] = vcvt_f32_f16(vget_low_f16(hl)); f[1] = vcvt_high_f32_f16(hl);
  f[2] = vcvt_f32_f16(vget_low_f16(hh)); f[3] = vcvt_high_f32_f16(hh);
}

static void neon_fp8(const uint8_t *W, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
  (void)N; float s8 = sc * 256.f;
  if (K % 16) {   // generic tail path (not hit by the real model)
    for (int n = n0; n < n1; n++) for (int m = 0; m < M; m++) {
      float a = 0; for (int k = 0; k < K; k++) a += E4M3[W[(size_t)n * K + k]] * x[(size_t)m * K + k];
      y[(size_t)m * ldy + n] = a * sc;
    }
    return;
  }
  int n = n0;
  for (; n + 4 <= n1; n += 4) {
    const uint8_t *w0 = W + (size_t)n * K;
    for (int m = 0; m < M; m++) {
      const float *xm = x + (size_t)m * K;
      float32x4_t a[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
      for (int k = 0; k < K; k += 16) {
        float32x4_t x0 = vld1q_f32(xm + k), x1 = vld1q_f32(xm + k + 4), x2 = vld1q_f32(xm + k + 8), x3 = vld1q_f32(xm + k + 12);
        for (int r = 0; r < 4; r++) {
          float32x4_t f[4]; fp8x16_f32(vld1q_u8(w0 + (size_t)r * K + k), f);
          a[r] = vfmaq_f32(a[r], f[0], x0); a[r] = vfmaq_f32(a[r], f[1], x1);
          a[r] = vfmaq_f32(a[r], f[2], x2); a[r] = vfmaq_f32(a[r], f[3], x3);
        }
      }
      for (int r = 0; r < 4; r++) y[(size_t)m * ldy + n + r] = vaddvq_f32(a[r]) * s8;
    }
  }
  for (; n < n1; n++)
    for (int m = 0; m < M; m++) {
      const float *xm = x + (size_t)m * K; float32x4_t a = vdupq_n_f32(0);
      for (int k = 0; k < K; k += 16) {
        float32x4_t f[4]; fp8x16_f32(vld1q_u8(W + (size_t)n * K + k), f);
        for (int q = 0; q < 4; q++) a = vfmaq_f32(a, f[q], vld1q_f32(xm + k + 4 * q));
      }
      y[(size_t)m * ldy + n] = vaddvq_f32(a) * s8;
    }
}

static void neon_bf16(const uint8_t *W8, int N, int K, float sc, const float *x, int M, float *y, int ldy, int n0, int n1) {
  (void)N; const uint16_t *W = (const uint16_t *)W8;
  for (int n = n0; n < n1; n++) {
    const uint16_t *w = W + (size_t)n * K;
    for (int m = 0; m < M; m++) {
      const float *xm = x + (size_t)m * K;
      float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
      for (int k = 0; k < K; k += 8) {
        uint16x8_t b = vld1q_u16(w + k);
        float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        float32x4_t f1 = vreinterpretq_f32_u32(vshll_high_n_u16(b, 16));
        a0 = vfmaq_f32(a0, f0, vld1q_f32(xm + k)); a1 = vfmaq_f32(a1, f1, vld1q_f32(xm + k + 4));
      }
      y[(size_t)m * ldy + n] = hsum(vaddq_f32(a0, a1)) * sc;
    }
  }
}

void kernels_ref_init(void) { init_luts(); KS = (kernel_set){ref_nvfp4, ref_fp8, ref_bf16, ref_f32, "ref"}; }
void kernels_neon_init(void) { init_luts(); KS = (kernel_set){neon_nvfp4, neon_fp8, neon_bf16, ref_f32, "neon"}; }

// ---------- linear ----------
gemm_fn kernel_for(const tensor *W) {
  switch (W->fmt) { case F_NVFP4: return KS.nvfp4; case F_FP8: return KS.fp8; case F_BF16: return KS.bf16; default: return KS.f32; }
}

void linear_st(const tensor *W, const float *x, int M, float *y) {
  int N = (int)W->shape[0], K = (int)W->shape[1];
  kernel_for(W)(W->data, N, K, W->scale, x, M, y, N, 0, N);
}

void linear(const tensor *W, const float *x, int M, float *y) {
  int N = (int)W->shape[0], K = (int)W->shape[1];
  gemm_fn f = kernel_for(W);
  int align = 16, chunks = g_threads * 4;
  int per = (N / chunks + align - 1) / align * align; if (per < align) per = align;
  int nch = (N + per - 1) / per;
  if (nch <= 1) { f(W->data, N, K, W->scale, x, M, y, N, 0, N); return; }
  par_for(nch, ^(size_t c) {
    int a = (int)c * per, b = a + per > N ? N : a + per;
    f(W->data, N, K, W->scale, x, M, y, N, a, b);
  });
}

void rmsnorm(float *y, const float *x, const float *w, int n, float eps) {
  double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
  float r = 1.f / sqrtf((float)(ss / n) + eps);
  for (int i = 0; i < n; i++) y[i] = w[i] * (x[i] * r);
}

void to_f32(const tensor *t, float *o) {
  size_t n = 1; for (int i = 0; i < t->ndim; i++) n *= t->shape[i];
  if (t->fmt == F_F32) memcpy(o, t->data, n * 4);
  else if (t->fmt == F_BF16) for (size_t i = 0; i < n; i++) o[i] = bf16f(((const uint16_t *)t->data)[i]);
  else if (t->fmt == F_FP8) for (size_t i = 0; i < n; i++) o[i] = E4M3[t->data[i]] * t->scale;
  else abort();
}

float *f32_copy(const tensor *t) {
  if (!t) return NULL;
  size_t n = 1; for (int i = 0; i < t->ndim; i++) n *= t->shape[i];
  float *o = malloc(n * 4); to_f32(t, o); return o;
}

#ifndef HAVE_ASM_KERNELS
int kernels_asm_init(void) { return 0; }
#endif
