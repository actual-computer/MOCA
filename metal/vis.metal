// nemotron-m5 vision tower kernels (Metal 4, compiled at runtime by nm5_vis.m: the installed Xcode SDK
// predates Metal 4, the macOS 27 runtime compiler does not). GEMMs use MetalPerformancePrimitives
// matmul2d (tensor ops on the M5 GPU's matrix units). Activations fp32 (parity), weights bf16.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

typedef tensor<device float, dextents<int32_t, 2>, tensor_inline> tf2;
typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> th2;
typedef tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tb2;

#define BM 128
#define BN 64

// C[M,N] = A[M,K] * W[N,K]^T   (A row-major ld K, W row-major bf16, C row-major ld N). Tile GBM x GBN, GSG simdgroups.
template <typename TA, int GBM, int GBN, int GSG>
kernel void vgemm(device const TA *A [[buffer(0)]], device const bfloat *W [[buffer(1)]], device float *C [[buffer(2)]],
                  constant int4 &d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
  int M = d.x, N = d.y, K = d.z;
  tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA((device TA *)A, dextents<int32_t, 2>(K, M));
  tb2 tB((device bfloat *)W, dextents<int32_t, 2>(K, N));
  tf2 tC(C, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(GBM, GBN, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<GSG>> op;
  auto mA = tA.slice(0, tg.y * GBM); auto mB = tB.slice(0, tg.x * GBN); auto mC = tC.slice(tg.x * GBN, tg.y * GBM);
  op.run(mA, mB, mC);
}
template [[host_name("vgemm_f")]] kernel void vgemm<float, 128, 64, 4>(device const float *, device const bfloat *, device float *, constant int4 &, uint3);
#define VG(a, b, s) template [[host_name("vgemm_f_" #a "_" #b "_" #s)]] kernel void vgemm<float, a, b, s>(device const float *, device const bfloat *, device float *, constant int4 &, uint3);
VG(128, 128, 4) VG(128, 128, 8) VG(64, 128, 4) VG(256, 64, 8) VG(64, 64, 4) VG(128, 64, 8) VG(256, 128, 8)
template [[host_name("vgemm_h")]] kernel void vgemm<half, 128, 64, 4>(device const half *, device const bfloat *, device float *, constant int4 &, uint3);

// Batched attention scores, one head per z: S_h[T,T] = Q_h[T,hd] K_h[T,hd]^T  (head-major contiguous)
template <typename TQ>
kernel void attn_qk(device const TQ *Q [[buffer(0)]], device const TQ *Kh [[buffer(1)]], device float *S [[buffer(2)]],
                    constant int4 &d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
  int T = d.x, hd = d.y; size_t ho = (size_t)tg.z * T * hd, so = (size_t)tg.z * T * T;
  tensor<device TQ, dextents<int32_t, 2>, tensor_inline> tA((device TQ *)Q + ho, dextents<int32_t, 2>(hd, T));
  tensor<device TQ, dextents<int32_t, 2>, tensor_inline> tB((device TQ *)Kh + ho, dextents<int32_t, 2>(hd, T));
  tf2 tC(S + so, dextents<int32_t, 2>(T, T));
  constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = tA.slice(0, tg.y * BM); auto mB = tB.slice(0, tg.x * BN); auto mC = tC.slice(tg.x * BN, tg.y * BM);
  op.run(mA, mB, mC);
}
template [[host_name("attn_qk_f")]] kernel void attn_qk<float>(device const float *, device const float *, device float *, constant int4 &, uint3);
template [[host_name("attn_qk_h")]] kernel void attn_qk<half>(device const half *, device const half *, device float *, constant int4 &, uint3);

// O_h[T,hd] = P_h[T,T] V_h[T,hd]; P type TP (float, or half written by softmax)
template <typename TP>
kernel void attn_pv(device const TP *P [[buffer(0)]], device const TP *V [[buffer(1)]], device float *O [[buffer(2)]],
                    constant int4 &d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
  int T = d.x, hd = d.y; size_t ho = (size_t)tg.z * T * hd, so = (size_t)tg.z * T * T;
  tensor<device TP, dextents<int32_t, 2>, tensor_inline> tA((device TP *)P + so, dextents<int32_t, 2>(T, T));
  tensor<device TP, dextents<int32_t, 2>, tensor_inline> tB((device TP *)V + ho, dextents<int32_t, 2>(hd, T));
  tf2 tC(O + ho, dextents<int32_t, 2>(hd, T));
  constexpr auto desc = matmul2d_descriptor(BM, 64, static_cast<int>(dynamic_extent), false, false, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = tA.slice(0, tg.y * BM); auto mB = tB.slice(tg.x * 64, 0); auto mC = tC.slice(tg.x * 64, tg.y * BM);
  op.run(mA, mB, mC);
}
template [[host_name("attn_pv_f")]] kernel void attn_pv<float>(device const float *, device const float *, device float *, constant int4 &, uint3);
template [[host_name("attn_pv_h")]] kernel void attn_pv<half>(device const half *, device const half *, device float *, constant int4 &, uint3);

// erf, Abramowitz & Stegun 7.1.26 (|err| <= 1.5e-7); Metal has no erf
static inline float erf_as(float x) {
  float a = fabs(x), t = 1.f / (1.f + 0.3275911f * a);
  float y = 1.f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-a * a);
  return copysign(y, x);
}

// ---------------- elementwise / row ops (threadgroup of 256 per row) ----------------
static inline float tg_sum(float v, threadgroup float *sh, uint tid, uint nt) {
  v = simd_sum(v);
  if ((tid & 31) == 0) sh[tid >> 5] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0; for (uint i = 0; i < nt / 32; i++) s += sh[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}
static inline float tg_max(float v, threadgroup float *sh, uint tid, uint nt) {
  v = simd_max(v);
  if ((tid & 31) == 0) sh[tid >> 5] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = -INFINITY; for (uint i = 0; i < nt / 32; i++) s = max(s, sh[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}

// mode 0: LayerNorm(x)*w+b ; mode 1: RMSNorm(x)*w. y may alias x. out f32 (oh=0) or half (oh=1)
kernel void norm_rows(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device const float *b [[buffer(2)]],
                      device void *y [[buffer(3)]], constant int4 &d [[buffer(4)]], constant float &eps [[buffer(5)]],
                      uint r [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
  threadgroup float sh[32];
  int n = d.x, mode = d.y, oh = d.z; device const float *xr = x + (size_t)r * n;
  float mu = 0;
  if (mode == 0) { float s = 0; for (int i = tid; i < n; i += nt) s += xr[i]; mu = tg_sum(s, sh, tid, nt) / n; }
  float v = 0; for (int i = tid; i < n; i += nt) { float t = xr[i] - mu; v += t * t; }
  float rs = rsqrt(tg_sum(v, sh, tid, nt) / n + eps);
  for (int i = tid; i < n; i += nt) {
    float o = (xr[i] - mu) * rs * w[i] + (mode == 0 ? b[i] : 0.f);
    if (oh) ((device half *)y)[(size_t)r * n + i] = (half)o; else ((device float *)y)[(size_t)r * n + i] = o;
  }
}

// y[r, c] = act(y[r,c] + b[c]); act 0 none, 1 gelu(erf), 2 relu^2. res != 0: x[r,c] += result instead.
// out half copy if oh (for half GEMM inputs): yh[r,c] = result
kernel void bias_act(device float *y [[buffer(0)]], device const float *b [[buffer(1)]], device float *x [[buffer(2)]],
                     device half *yh [[buffer(3)]], constant int4 &d [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  int N = d.x, act = d.y, res = d.z, oh = d.w;
  float v = y[i] + b[i % N];
  if (act == 1) v = 0.5f * v * (1.f + erf_as(v * 0.70710678118654752f));
  else if (act == 2) { v = max(v, 0.f); v = v * v; }
  if (res) x[i] += v; else y[i] = v;
  if (oh) yh[i] = (half)v;
}

// qkv[T,3C] + bias -> Q*scale, K, V head-major [NH][T][hd] (float or half)
template <typename TO>
kernel void qkv_split(device const float *qkv [[buffer(0)]], device const float *b [[buffer(1)]], device TO *Q [[buffer(2)]],
                      device TO *Kh [[buffer(3)]], device TO *V [[buffer(4)]], constant int4 &d [[buffer(5)]],
                      constant float &sc [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  int T = d.x, C = d.y, hd = d.z, C3 = 3 * C;
  int t = i / C3, c = i % C3; if (t >= T) return;
  float v = qkv[i] + b[c];
  int part = c / C, cc = c % C, h = cc / hd, e = cc % hd;
  size_t o = ((size_t)h * T + t) * hd + e;
  if (part == 0) Q[o] = (TO)(v * sc); else if (part == 1) Kh[o] = (TO)v; else V[o] = (TO)v;
}
template [[host_name("qkv_split_f")]] kernel void qkv_split<float>(device const float *, device const float *, device float *, device float *, device float *, constant int4 &, constant float &, uint);
template [[host_name("qkv_split_h")]] kernel void qkv_split<half>(device const float *, device const float *, device half *, device half *, device half *, constant int4 &, constant float &, uint);

// qkv split with per-part precision: d.w bit0 = Q f32, bit3 = K f32, bit1 = V f32 (else half), bit2 = center K/V; Q scaled by sc
kernel void qkv_split_m(device const float *qkv [[buffer(0)]], device const float *b [[buffer(1)]], device void *Q [[buffer(2)]],
                        device void *Kh [[buffer(3)]], device void *V [[buffer(4)]], constant int4 &d [[buffer(5)]],
                        constant float &sc [[buffer(6)]], device const float *mu [[buffer(7)]], uint i [[thread_position_in_grid]]) {
  int T = d.x, C = d.y, hd = d.z, C3 = 3 * C;
  int t = i / C3, c = i % C3; if (t >= T) return;
  float v = qkv[i] + b[c];
  int part = c / C, cc = c % C, h = cc / hd, e = cc % hd;
  size_t o = ((size_t)h * T + t) * hd + e;
  bool f = part == 0 ? (d.w & 1) : part == 1 ? (d.w & 8) : (d.w & 2);
  if ((d.w & 4) && part) v -= mu[c - C];   // centered K and V (softmax-invariant for K; V mean added back after P.V)
  device void *dst = part == 0 ? Q : part == 1 ? Kh : V; if (part == 0) v *= sc;
  if (f) ((device float *)dst)[o] = v; else ((device half *)dst)[o] = (half)v;
}

// column means of the K|V part of qkv[T,3C] (+bias): pass 1 partial sums over row stripes, pass 2 reduce
kernel void kv_colsum(device const float *qkv [[buffer(0)]], device float *part [[buffer(1)]], constant int4 &d [[buffer(2)]],
                      uint2 g [[thread_position_in_grid]]) {
  int T = d.x, C = d.y, NB = d.z; int c = g.x; if (c >= 2 * C) return;
  float s = 0; for (int t = g.y; t < T; t += NB) s += qkv[(size_t)t * 3 * C + C + c];
  part[(size_t)g.y * 2 * C + c] = s;
}
kernel void kv_colmean(device const float *part [[buffer(0)]], device const float *b [[buffer(1)]], device float *mu [[buffer(2)]],
                       constant int4 &d [[buffer(3)]], uint c [[thread_position_in_grid]]) {
  int T = d.x, C = d.y, NB = d.z; if ((int)c >= 2 * C) return;
  float s = 0; for (int k = 0; k < NB; k++) s += part[(size_t)k * 2 * C + c];
  mu[c] = s / T + b[C + c];
}
// merge heads and add back the V mean (mu + C)
kernel void merge_heads_mu(device const float *O [[buffer(0)]], device float *att [[buffer(1)]], constant int4 &d [[buffer(2)]],
                           device const float *mu [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  int T = d.x, C = d.y, hd = d.z; int t = i / C, c = i % C; if (t >= T) return;
  att[i] = O[((size_t)(c / hd) * T + t) * hd + c % hd] + mu[C + c];
}

// in-place softmax over rows of length T (rows = NH*T). ph: also/instead write half P (same index, half buffer)
kernel void softmax_rows(device float *S [[buffer(0)]], device half *P [[buffer(1)]], constant int4 &d [[buffer(2)]],
                         uint r [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]]) {
  threadgroup float sh[32];
  int T = d.x, ph = d.y; device float *s = S + (size_t)r * T;
  float m = -INFINITY; for (int i = tid; i < T; i += nt) m = max(m, s[i]);
  m = tg_max(m, sh, tid, nt);
  float z = 0; for (int i = tid; i < T; i += nt) z += exp(s[i] - m);
  float iz = 1.f / tg_sum(z, sh, tid, nt);
  if (ph) { device half *p = P + (size_t)r * T; for (int i = tid; i < T; i += nt) p[i] = (half)(exp(s[i] - m) * iz); }
  else for (int i = tid; i < T; i += nt) s[i] = exp(s[i] - m) * iz;
}

// O head-major [NH][T][hd] -> att [T][C]
kernel void merge_heads(device const float *O [[buffer(0)]], device float *att [[buffer(1)]], constant int4 &d [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
  int T = d.x, C = d.y, hd = d.z; int t = i / C, c = i % C; if (t >= T) return;
  att[i] = O[((size_t)(c / hd) * T + t) * hd + c % hd];
}

// features f[rows*cols, C] (after prefix) -> pixel-shuffled ps[(rows/2)*(cols/2), 4C]
kernel void pixel_shuffle(device const float *f [[buffer(0)]], device float *ps [[buffer(1)]], constant int4 &d [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
  int cols = d.x, C = d.y, nout = d.z, oc = cols / 2, C4 = 4 * C;
  int o = i / C4, k = i % C4; if (o >= nout) return;
  int ii = o / oc, jj = o % oc, rr = k / (2 * C), cc = (k / C) & 1, c = k % C;
  ps[i] = f[((size_t)(2 * ii + rr) * cols + 2 * jj + cc) * C + c];
}

// ---------------- fused (flash) attention, fp32 ----------------
// One threadgroup (4 simdgroups) per (64-query block, head). S = Q K^T per 64-key block via matmul2d into a
// cooperative tensor, staged in threadgroup memory for an online softmax by plain threads (2 per row), then
// O += P V (matmul2d multiply_accumulate into a cooperative tensor rescaled per row). Q pre-scaled.
template <int FQ, int FK>
kernel void flash_attn(device const float *Q [[buffer(0)]], device const float *Kh [[buffer(1)]], device const float *V [[buffer(2)]],
                       device float *O [[buffer(3)]], constant int4 &d [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int FHD = 80, TPR = 128 / FQ, CPT = FK / TPR;   // threads per row, columns per thread
  int T = d.x; const int hd = FHD; size_t ho = (size_t)tg.z * T * hd; int q0 = tg.y * FQ;
  tf2 tQ((device float *)Q + ho, dextents<int32_t, 2>(hd, T)), tK((device float *)Kh + ho, dextents<int32_t, 2>(hd, T));
  tf2 tV((device float *)V + ho, dextents<int32_t, 2>(hd, T)), tO(O + ho, dextents<int32_t, 2>(hd, T));
  threadgroup float Pm[FQ * FK]; threadgroup float mrow[FQ], lrow[FQ], arow[FQ];
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tP(Pm, dextents<int32_t, 2>(FK, FQ));
  constexpr auto d1 = matmul2d_descriptor(FQ, FK, FHD, false, true, false);
  constexpr auto d2 = matmul2d_descriptor(FQ, FHD, FK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<4>> op1;
  matmul2d<d2, execution_simdgroups<4>> op2;
  auto mQ = tQ.slice(0, q0);
  auto mV0 = tV.slice(0, 0);
  auto Oc = op2.template get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
  #pragma unroll
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0;
  for (int i = tid; i < FQ; i += 128) { mrow[i] = -INFINITY; lrow[i] = 0; }
  int r = tid / TPR, part = tid % TPR;
  for (int kb = 0; kb < T; kb += FK) {
    auto mK = tK.slice(0, kb);
    auto Sc = op1.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
    op1.run(mQ, mK, Sc);
    Sc.store(tP);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nk = min(FK, T - kb);
    threadgroup float *pr = Pm + r * FK + part * CPT;
    float mx = -INFINITY;
    for (int j = 0; j < CPT; j++) if (part * CPT + j < nk) mx = max(mx, pr[j]);
    for (int o = 1; o < TPR; o <<= 1) mx = max(mx, simd_shuffle_xor(mx, o));
    float mo = mrow[r], mn = max(mo, mx), s = 0;
    for (int j = 0; j < CPT; j++) { float p = part * CPT + j < nk ? precise::exp(pr[j] - mn) : 0.f; pr[j] = p; s += p; }
    for (int o = 1; o < TPR; o <<= 1) s += simd_shuffle_xor(s, o);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) { float a = precise::exp(mo - mn); arow[r] = a; lrow[r] = lrow[r] * a + s; mrow[r] = mn; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) { auto ix = Oc.get_multidimensional_index(i); Oc[i] *= arow[ix[1]]; }
    auto mV = tV.slice(0, kb);
    op2.run(tP, mV, Oc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma unroll
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) { auto ix = Oc.get_multidimensional_index(i); Oc[i] /= lrow[ix[1]]; }
  auto mO = tO.slice(0, q0);
  Oc.store(mO);
}
#define FA(q, k) template [[host_name("flash_attn_" #q "_" #k)]] kernel void flash_attn<q, k>(device const float *, device const float *, device const float *, device float *, constant int4 &, uint3, uint);
FA(64, 64) FA(64, 32) FA(128, 32) FA(32, 64) FA(32, 128) FA(16, 64) FA(16, 128)

// ---------------- fused (flash) attention, half Q/K/V, fp32 S / softmax / O accumulation ----------------
// Q pre-scaled by log2(e)/sqrt(hd) (softmax in base 2). S = Q K^T accumulates in fp32 (cooperative tensor),
// online softmax in fp32 by plain threads, P stored as half for O += P V (fp32 accumulate).
template <int FQ, int FK, int NSG, typename TQ, typename TP>
kernel void flash_attn_h(device const TQ *Q [[buffer(0)]], device const TQ *Kh [[buffer(1)]], device const TP *V [[buffer(2)]],
                         device float *O [[buffer(3)]], constant int4 &d [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int NT = 32 * NSG, FHD = 80, TPR = NT / FQ, CPT = FK / TPR;
  int T = d.x; const int hd = FHD; size_t ho = (size_t)tg.z * T * hd; int q0 = tg.y * FQ;
  tensor<device TQ, dextents<int32_t, 2>, tensor_inline> tQ((device TQ *)Q + ho, dextents<int32_t, 2>(hd, T)), tK((device TQ *)Kh + ho, dextents<int32_t, 2>(hd, T));
  tensor<device TP, dextents<int32_t, 2>, tensor_inline> tV((device TP *)V + ho, dextents<int32_t, 2>(hd, T)); tf2 tO(O + ho, dextents<int32_t, 2>(hd, T));
  threadgroup float Sm[FQ * FK]; threadgroup TP Pm[FQ * FK]; threadgroup float mrow[FQ], lrow[FQ], arow[FQ];
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(Sm, dextents<int32_t, 2>(FK, FQ));
  tensor<threadgroup TP, dextents<int32_t, 2>, tensor_inline> tP(Pm, dextents<int32_t, 2>(FK, FQ));
  constexpr auto d1 = matmul2d_descriptor(FQ, FK, FHD, false, true, false);
  constexpr auto d2 = matmul2d_descriptor(FQ, FHD, FK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<NSG>> op1;
  matmul2d<d2, execution_simdgroups<NSG>> op2;
  auto mQ = tQ.slice(0, q0);
  auto mV0 = tV.slice(0, 0);
  auto Oc = op2.template get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
  #pragma unroll
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0;
  for (int i = tid; i < FQ; i += NT) { mrow[i] = -INFINITY; lrow[i] = 0; }
  int r = tid / TPR, part = tid % TPR;
  for (int kb = 0; kb < T; kb += FK) {
    auto mK = tK.slice(0, kb);
    auto Sc = op1.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
    op1.run(mQ, mK, Sc);
    Sc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nk = min(FK, T - kb);
    threadgroup float *sr = Sm + r * FK + part * CPT; threadgroup TP *pr = Pm + r * FK + part * CPT;
    float mx = -INFINITY;
    for (int j = 0; j < CPT; j++) if (part * CPT + j < nk) mx = max(mx, sr[j]);
    for (int o = 1; o < TPR; o <<= 1) mx = max(mx, simd_shuffle_xor(mx, o));
    float mo = mrow[r], mn = max(mo, mx), s = 0;
    for (int j = 0; j < CPT; j++) { float p = part * CPT + j < nk ? exp2(sr[j] - mn) : 0.f; TP ph = (TP)p; pr[j] = ph; s += (float)ph; }
    for (int o = 1; o < TPR; o <<= 1) s += simd_shuffle_xor(s, o);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) { float a = exp2(mo - mn); arow[r] = a; lrow[r] = lrow[r] * a + s; mrow[r] = mn; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) { auto ix = Oc.get_multidimensional_index(i); Oc[i] *= arow[ix[1]]; }
    auto mV = tV.slice(0, kb);
    op2.run(tP, mV, Oc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma unroll
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) { auto ix = Oc.get_multidimensional_index(i); Oc[i] /= lrow[ix[1]]; }
  auto mO = tO.slice(0, q0);
  Oc.store(mO);
}
#define FAH(q, k, s, a, b, n) template [[host_name("flash_attn_" #n "_" #q "_" #k "_" #s)]] kernel void flash_attn_h<q, k, s, a, b>(device const a *, device const a *, device const b *, device float *, constant int4 &, uint3, uint);
#define FAH4(q, k, s) FAH(q, k, s, half, half, h) FAH(q, k, s, half, float, hf) FAH(q, k, s, float, half, fh)
FAH4(32, 64, 4) FAH4(64, 64, 4) FAH4(32, 128, 4) FAH4(64, 32, 4) FAH4(128, 32, 4) FAH4(64, 64, 8) FAH4(128, 64, 8) FAH4(128, 32, 8)

// ---------------- flash attention, one independent simdgroup per FQ-query block ----------------
// Same math as flash_attn_h, but each simdgroup owns its own S/P staging and row state, so the online softmax
// synchronizes with simdgroup barriers only (no threadgroup-wide barriers). NSG simdgroups per threadgroup.
template <int FQ, int FK, int NSG, typename TQ, typename TK, typename TP>
kernel void flash_sg(device const TQ *Q [[buffer(0)]], device const TK *Kh [[buffer(1)]], device const TP *V [[buffer(2)]],
                     device float *O [[buffer(3)]], constant int4 &d [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int FHD = 80, TPR = 32 / FQ, CPT = FK / TPR;
  int T = d.x; const int hd = FHD; size_t ho = (size_t)tg.z * T * hd; int q0 = (tg.y * NSG + sg) * FQ;
  if (q0 >= T) return;
  tensor<device TQ, dextents<int32_t, 2>, tensor_inline> tQ((device TQ *)Q + ho, dextents<int32_t, 2>(hd, T));
  tensor<device TK, dextents<int32_t, 2>, tensor_inline> tK((device TK *)Kh + ho, dextents<int32_t, 2>(hd, T));
  tensor<device TP, dextents<int32_t, 2>, tensor_inline> tV((device TP *)V + ho, dextents<int32_t, 2>(hd, T)); tf2 tO(O + ho, dextents<int32_t, 2>(hd, T));
  threadgroup float Sa[NSG][FQ * FK]; threadgroup TP Pa[NSG][FQ * FK]; threadgroup float Aa[NSG][FQ];
  threadgroup float *Sm = Sa[sg]; threadgroup TP *Pm = Pa[sg]; threadgroup float *arow = Aa[sg];
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(Sm, dextents<int32_t, 2>(FK, FQ));
  tensor<threadgroup TP, dextents<int32_t, 2>, tensor_inline> tP(Pm, dextents<int32_t, 2>(FK, FQ));
  constexpr auto d1 = matmul2d_descriptor(FQ, FK, FHD, false, true, false);
  constexpr auto d2 = matmul2d_descriptor(FQ, FHD, FK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<1>> op1;
  matmul2d<d2, execution_simdgroups<1>> op2;
  auto mQ = tQ.slice(0, q0);
  auto mV0 = tV.slice(0, 0);
  auto Oc = op2.template get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
  #pragma unroll
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0;
  int r = lane / TPR, part = lane % TPR;
  float mrow = -INFINITY, lrow = 0;
  for (int kb = 0; kb < T; kb += FK) {
    auto mK = tK.slice(0, kb);
    auto Sc = op1.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
    op1.run(mQ, mK, Sc);
    Sc.store(tS);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    int nk = min(FK, T - kb);
    threadgroup float *sr = Sm + r * FK + part * CPT; threadgroup TP *pr = Pm + r * FK + part * CPT;
    float mx = -INFINITY;
    if (nk == FK) { for (int j = 0; j < CPT; j++) mx = max(mx, sr[j]); }
    else for (int j = 0; j < CPT; j++) if (part * CPT + j < nk) mx = max(mx, sr[j]);
    for (int o = 1; o < TPR; o <<= 1) mx = max(mx, simd_shuffle_xor(mx, o));
    float mn = max(mrow, mx), s = 0;
    if (nk == FK) { for (int j = 0; j < CPT; j++) { TP ph = (TP)exp2(sr[j] - mn); pr[j] = ph; s += (float)ph; } }
    else for (int j = 0; j < CPT; j++) { TP ph = (TP)(part * CPT + j < nk ? exp2(sr[j] - mn) : 0.f); pr[j] = ph; s += (float)ph; }
    for (int o = 1; o < TPR; o <<= 1) s += simd_shuffle_xor(s, o);
    float a = exp2(mrow - mn); lrow = lrow * a + s; mrow = mn;
    if (part == 0) arow[r] = a;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) { auto ix = Oc.get_multidimensional_index(i); Oc[i] *= arow[ix[1]]; }
    auto mV = tV.slice(0, kb);
    op2.run(tP, mV, Oc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (part == 0) arow[r] = 1.f / lrow;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) { auto ix = Oc.get_multidimensional_index(i); Oc[i] *= arow[ix[1]]; }
  auto mO = tO.slice(0, q0);
  Oc.store(mO);
}
#define FSG(q, k, s, a, kk, b, n) template [[host_name("flash_sg" #n "_" #q "_" #k "_" #s)]] kernel void flash_sg<q, k, s, a, kk, b>(device const a *, device const kk *, device const b *, device float *, constant int4 &, uint3, uint, uint);
#define FSG4(q, k, s) FSG(q, k, s, half, half, half, hhh) FSG(q, k, s, float, float, float, fff) FSG(q, k, s, float, float, half, ffh) FSG(q, k, s, half, half, float, hhf) \
  FSG(q, k, s, float, half, float, fhf) FSG(q, k, s, half, float, float, hff) FSG(q, k, s, float, half, half, fhh)
FSG4(16, 64, 4) FSG4(16, 32, 4) FSG4(32, 32, 4) FSG4(16, 64, 2) FSG4(32, 64, 2) FSG4(16, 128, 2) FSG4(32, 32, 2) FSG4(16, 32, 2)
