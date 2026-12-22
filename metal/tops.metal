// nemotron-m5 prefill tensor-op kernels (Metal 4.1, compiled at runtime by nm5_metal.m from the embedded
// build/tops_src.h). MetalPerformancePrimitives matmul2d drives the M5 GPU matrix units: half activations x
// fp8 / bf16 weights read directly from the model map, NVFP4 tiles dequantized exactly into threadgroup half.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

enum { F_RELU2 = 1, F_HALF = 2, F_ACCUM = 4 };
struct GP { int M, N, K, lda, ldy, flags; float scale; int _p; };

typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> th2;
typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tgh2;

constant half fp4v[16] = {0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h, -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h};
static inline half e4m3h(uchar b) {   // e4m3fn -> half, exact
  uint s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  half v = e == 0 ? (half)((float)m * 0.001953125f) : as_type<half>((ushort)(((e + 8) << 10) | (m << 7)));
  return s ? -v : v;
}

// 64 (n) x 64 (k) NVFP4 tile block -> threadgroup half Bt[n][k]. 128 threads: thread = (row, 32 k).
// W: nvfp4_t16x64 tensor base, KT = K/64 tiles per 16-row block, rows >= N are zero.
static inline void dq64(device const uchar *W, int N, int KT, int n0, int kt, threadgroup half *Bt, uint tid) {
  int r = tid >> 1, hk = (tid & 1) * 32, n = n0 + r;
  threadgroup half *dst = Bt + r * 64 + hk;
  if (n >= N) { for (int j = 0; j < 32; j++) dst[j] = 0; return; }
  device const uchar *tile = W + ((size_t)(n >> 4) * KT + kt) * 576;
  uint4 q = *(device const uint4 *)(tile + (n & 15) * 32 + hk / 2);
  device const uchar *sc = tile + 512 + (n & 15) * 4 + hk / 16;
  half s0 = e4m3h(sc[0]), s1 = e4m3h(sc[1]);
  uint w[4] = {q.x, q.y, q.z, q.w};
  #pragma unroll
  for (int j = 0; j < 32; j++) dst[j] = fp4v[(w[j >> 3] >> ((j & 7) * 4)) & 15] * (j < 16 ? s0 : s1);
}

template <typename CT>
static inline void epilog(thread CT &Cc, int m0, int n0, int M, int N, device void *Y, int ldy, int flags, float scale) {
  #pragma unroll
  for (uint16_t i = 0; i < Cc.get_capacity(); ++i) {
    if (!Cc.is_valid_element(i)) continue;
    auto ix = Cc.get_multidimensional_index(i);
    int r = m0 + ix[1], c = n0 + ix[0];
    if (r >= M || c >= N) continue;
    float v = Cc[i] * scale;
    if (flags & F_RELU2) { v = max(v, 0.f); v = v * v; }
    size_t o = (size_t)r * ldy + c;
    if (flags & F_ACCUM) ((device float *)Y)[o] += v;
    else if (flags & F_HALF) ((device half *)Y)[o] = (half)v;
    else ((device float *)Y)[o] = v;
  }
}

// ---- dense GEMM: Y[M,N] (epilogue) = scale * A[M,K] W[N,K]^T. FMT 2 fp8, 3 bf16 (A half), 4 bf16 (A f32)
template <int FMT, int BM>
kernel void tgemm(device const void *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device void *Y [[buffer(2)]],
                  constant GP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
  int m0 = tg.y * BM, n0 = tg.x * 64;
  constexpr auto desc = matmul2d_descriptor(BM, 64, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  if (FMT == 4) {
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tA((device float *)A, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>({1, p.lda}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat *)W, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0); auto mB = tB.slice(0, n0);
    auto Cc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, Cc); epilog(Cc, m0, n0, p.M, p.N, Y, p.ldy, p.flags, p.scale);
  } else {
    th2 tA((device half *)A, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>({1, p.lda}));
    auto mA = tA.slice(0, m0);
    if (FMT == 2) {
      tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tB((device uchar *)W, dextents<int32_t, 2>(p.K, p.N));
      auto mB = tB.slice(0, n0);
      auto Cc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
      op.run(mA, mB, Cc); epilog(Cc, m0, n0, p.M, p.N, Y, p.ldy, p.flags, p.scale);
    } else {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat *)W, dextents<int32_t, 2>(p.K, p.N));
      auto mB = tB.slice(0, n0);
      auto Cc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
      op.run(mA, mB, Cc); epilog(Cc, m0, n0, p.M, p.N, Y, p.ldy, p.flags, p.scale);
    }
  }
}
template [[host_name("tgemm_fp8")]] kernel void tgemm<2, 128>(device const void *, device const uchar *, device void *, constant GP &, uint2);
template [[host_name("tgemm_bf16")]] kernel void tgemm<3, 128>(device const void *, device const uchar *, device void *, constant GP &, uint2);
template [[host_name("tgemm_bf16x")]] kernel void tgemm<4, 128>(device const void *, device const uchar *, device void *, constant GP &, uint2);

// ---- dense NVFP4 GEMM (tiles dequantized into threadgroup memory per 64-k step)
template <int BM>
kernel void tgemm_nv(device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device void *Y [[buffer(2)]],
                     constant GP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  int m0 = tg.y * BM, n0 = tg.x * 64, KT = p.K / 64;
  threadgroup half Bt[64 * 64];
  th2 tA((device half *)A, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>({1, p.lda}));
  tgh2 tB(Bt, dextents<int32_t, 2>(64, 64));
  constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA0 = tA.slice(0, m0);
  auto Cc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
  for (uint16_t i = 0; i < Cc.get_capacity(); ++i) if (Cc.is_valid_element(i)) Cc[i] = 0;
  for (int kt = 0; kt < KT; kt++) {
    dq64(W, p.N, KT, n0, kt, Bt, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = tA.slice(kt * 64, m0);
    op.run(mA, tB, Cc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  epilog(Cc, m0, n0, p.M, p.N, Y, p.ldy, p.flags, p.scale);
}
template [[host_name("tgemm_nv")]] kernel void tgemm_nv<128>(device const half *, device const uchar *, device void *, constant GP &, uint2, uint);

// ---- batched router (same selection rule as nm5.metal router_topk; one threadgroup of >= E threads per row)
kernel void router_rows(device const float *logit [[buffer(0)]], device const float *bias [[buffer(1)]],
                        device uint *idx [[buffer(2)]], device float *wt [[buffer(3)]],
                        constant uint4 &p [[buffer(4)]],   // E, k, scale bits, norm
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint tn [[threads_per_threadgroup]]) {
  threadgroup float bv[32]; threadgroup uint bi[32]; threadgroup float sel_s[64]; threadgroup uint sel_i[64];
  uint E = p.x, K = p.y;
  logit += (size_t)row * E; idx += row * 64; wt += row * 64;
  float s = tid < E ? 1.0f / (1.0f + exp(-logit[tid])) : 0.0f;
  float key = tid < E ? s + bias[tid] : -INFINITY;
  for (uint j = 0; j < K; j++) {
    float m = simd_max(key);
    uint cand = (key == m) ? tid : 0xffffffffu;
    cand = simd_min(cand);
    if (lane == 0) { bv[sg] = m; bi[sg] = cand; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float best = -INFINITY; uint b = 0;
      for (uint i = 0; i < tn / 32; i++) if (bv[i] > best || (bv[i] == best && bi[i] < b)) { best = bv[i]; b = bi[i]; }
      sel_i[j] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == sel_i[j]) { sel_s[j] = s; key = -INFINITY; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (uint j = 0; j < K; j++) sum += sel_s[j];
    float sc = as_type<float>(p.z) / (p.w ? sum : 1.0f);
    for (uint j = 0; j < K; j++) { idx[j] = sel_i[j]; wt[j] = sel_s[j] * sc; }
  }
}

// ---- grouped routed experts for prefill. Rows (t, j) are bucketed by expert: cnt/off/cur [E], perm[pos] = t*K+j,
// inv[t*K+j] = pos. One threadgroup (1024 threads) does count + scan + scatter (T*K <= a few 100k entries).
kernel void moe_bucket(device const uint *idx [[buffer(0)]], device uint *cnt [[buffer(1)]], device uint *off [[buffer(2)]],
                       device uint *perm [[buffer(3)]], device uint *inv [[buffer(4)]], constant uint4 &p [[buffer(5)]],   // T, K, E
                       uint tid [[thread_position_in_threadgroup]], uint tn [[threads_per_threadgroup]]) {
  uint T = p.x, K = p.y, E = p.z, n = T * K;
  threadgroup atomic_uint c[1024]; threadgroup uint o[1024];
  for (uint e = tid; e < E; e += tn) atomic_store_explicit(&c[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n; i += tn) atomic_fetch_add_explicit(&c[idx[(i / K) * 64 + i % K]], 1, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { uint s = 0; for (uint e = 0; e < E; e++) { uint v = atomic_load_explicit(&c[e], memory_order_relaxed); o[e] = s; cnt[e] = v; off[e] = s; s += v; } }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < E; e += tn) atomic_store_explicit(&c[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n; i += tn) {
    uint e = idx[(i / K) * 64 + i % K];
    uint pos = o[e] + atomic_fetch_add_explicit(&c[e], 1, memory_order_relaxed);
    perm[pos] = i; inv[i] = pos;
  }
}
// Xp[pos] = X[perm[pos] / K] (half rows of L)
kernel void moe_gather(device const half *X [[buffer(0)]], device const uint *perm [[buffer(1)]], device half *Xp [[buffer(2)]],
                       constant uint4 &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {   // n, K, L
  uint L = p.z, pos = i / L, c = i % L; if (pos >= p.x) return;
  Xp[i] = X[(size_t)(perm[pos] / p.y) * L + c];
}
// grouped expert GEMM: threadgroup (n-tile, expert e) loops over its rows. A = Ap rows [off, off+cnt) (half, ld K),
// W_e = wbase + tab[e*2 + which] (nvfp4 [N,K]), scale gs[e*2 + which]. up: relu2 -> half; down: f32.
template <int BM>
kernel void moe_grouped(device const half *Ap [[buffer(0)]], device const uchar *wbase [[buffer(1)]], device const ulong *tab [[buffer(2)]],
                        device const float *gs [[buffer(3)]], device const uint *cnt [[buffer(4)]], device const uint *off [[buffer(5)]],
                        device void *Y [[buffer(6)]], constant int4 &p [[buffer(7)]],   // N, K, which (0 up / 1 down), flags
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  int e = tg.y, n0 = tg.x * 64, N = p.x, K = p.y, KT = K / 64, which = p.z;
  int ce = cnt[e]; if (ce == 0) return;
  int o = off[e];
  device const uchar *W = wbase + tab[e * 2 + which];
  float sc = gs[e * 2 + which];
  threadgroup half Bt[64 * 64];
  tgh2 tB(Bt, dextents<int32_t, 2>(64, 64));
  constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  th2 tA((device half *)Ap + (size_t)o * K, dextents<int32_t, 2>(K, ce));
  for (int m0 = 0; m0 < ce; m0 += BM) {
    auto mA0 = tA.slice(0, m0);
    auto Cc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    for (uint16_t i = 0; i < Cc.get_capacity(); ++i) if (Cc.is_valid_element(i)) Cc[i] = 0;
    for (int kt = 0; kt < KT; kt++) {
      dq64(W, N, KT, n0, kt, Bt, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto mA = tA.slice(kt * 64, m0);
      op.run(mA, tB, Cc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    epilog(Cc, o + m0, n0, o + ce, N, Y, N, p.w, sc);
  }
}
template [[host_name("moe_grouped")]] kernel void moe_grouped<64>(device const half *, device const uchar *, device const ulong *, device const float *,
  device const uint *, device const uint *, device void *, constant int4 &, uint2, uint);
// r[t, c] = sum_j wt[t*64+j] * Yd[inv[t*K+j], c]
kernel void moe_combine(device const float *Yd [[buffer(0)]], device const uint *inv [[buffer(1)]], device const float *wt [[buffer(2)]],
                        device float *r [[buffer(3)]], constant uint4 &p [[buffer(4)]], uint i [[thread_position_in_grid]]) {   // T, K, L
  uint L = p.z, t = i / L, c = i % L; if (t >= p.x) return;
  float a = 0; for (uint j = 0; j < p.y; j++) a += wt[t * 64 + j] * Yd[(size_t)inv[t * p.y + j] * L + c];
  r[i] = a;
}
