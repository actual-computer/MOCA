// nemotron-m5 Metal decode kernels (role G). Batch-1 (M=1) GEMV + Mamba2 step + GQA attention.
// Weights are read zero-copy from D's model.bin (LAYOUT.md v2). Activations into GEMVs are half
// (fp16), accumulation is fp32. See metal/NOTES (NOTES-G.md) for layouts and measured GB/s.
#include <metal_stdlib>
using namespace metal;

// ---- format helpers -------------------------------------------------------------------------
// e2m1 nibble -> half: bits (c&7)<<9 | sign<<15 is exactly value * 2^-14 (subnormal trick); the
// 2^14 is folded into the final scale. e4m3 byte -> half: (b&0x7f)<<7 | (b&0x80)<<8 = value*2^-8.
// Pair form: w holds nibbles n0..n7; fp4pair(w >> 4j) = half2(n_j, n_{j+4}) * 2^-14.
static inline float2 fp4pair(uint w) {
  uint a = ((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12);
  return float2(as_type<half2>(a));
}
// fp8 pair: bytes 0 and 2 of w -> (b0, b2) * 2^-8
static inline float2 fp8pair(uint w) {
  uint a = ((w & 0x007f007fu) << 7) | ((w & 0x00800080u) << 8);
  return float2(as_type<half2>(a));
}
static inline float e4m3f(uint b) { return float(as_type<half>(ushort(((b & 0x7fu) << 7) | ((b & 0x80u) << 8)))) * 256.0f; }

// 8 nibbles (k0..k7) dot 8 halves
static inline float dot8_fp4(uint w, half4 xa, half4 xb) {
  float2 a = fp4pair(w), b = fp4pair(w >> 4), c = fp4pair(w >> 8), d = fp4pair(w >> 12);
  float2 s = a * float2(xa.x, xb.x);
  s = fma(b, float2(xa.y, xb.y), s);
  s = fma(c, float2(xa.z, xb.z), s);
  s = fma(d, float2(xa.w, xb.w), s);
  return s.x + s.y;
}
// 4 fp8 bytes (k0..k3) dot 4 halves
static inline float dot4_fp8(uint w, half4 x) {
  float2 a = fp8pair(w), b = fp8pair(w >> 8);   // (k0,k2), (k1,k3)
  float2 s = a * float2(x.x, x.z);
  s = fma(b, float2(x.y, x.w), s);
  return s.x + s.y;
}

// ---- NVFP4 t16x64 segmented GEMV --------------------------------------------------------------
// One threadgroup = one 16-row block (tg.x) of one output group (tg.y). An output group sums over
// a list of segments: y[rb*16+r] (+)= sum_s c_s * W_s[r,:] . x_s. Plain GEMV = 1 group, 1 seg;
// routed MoE up = 22 groups x 1 seg (shared x); routed MoE down = 1 group x 22 segs.
// Lane l of a simdgroup reads row l>>1, half l&1 (16 B nibbles = 2 scale groups) of a 576 B tile:
// the simdgroup's 32 x 16 B loads cover the tile's 512 nibble bytes contiguously.
struct NvSeg { ulong woff; uint xoff; uint kt; float c; uint _p; };   // 24 B (ulong aligned)
struct NvGrp { uint seg0, seg1, yoff, flags; };                       // flags: 1 relu2, 2 half out, 4 accumulate
constant float FP4_FOLD = 16384.0f * 256.0f;                          // 2^14 (fp4) * 2^8 (e4m3 scale)

kernel void nvfp4_gemv(device const uchar *W [[buffer(0)]], device const half *X [[buffer(1)]],
                       device float *Y [[buffer(2)]], device half *Yh [[buffer(3)]],
                       device const NvSeg *segs [[buffer(4)]], device const NvGrp *grps [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[32][16];
  NvGrp g = grps[tg.y];
  uint rb = tg.x, r = lane >> 1, hh = lane & 1;
  float acc = 0.0f;
  for (uint s = g.seg0; s < g.seg1; s++) {
    NvSeg sd = segs[s];
    device const uchar *base = W + sd.woff + (ulong)rb * sd.kt * 576 + r * 32 + hh * 16;
    device const uchar *sbase = W + sd.woff + (ulong)rb * sd.kt * 576 + 512 + r * 4 + hh * 2;
    device const half4 *xb = (device const half4 *)(X + sd.xoff + hh * 32);
    float a = 0.0f;
    uint k = sg;
    for (; k + nsg < sd.kt; k += 2 * nsg) {   // 2 tiles in flight per lane
      uint4 q0 = *(device const uint4 *)(base + (ulong)k * 576);
      uint4 q1 = *(device const uint4 *)(base + (ulong)(k + nsg) * 576);
      uint s0 = *(device const ushort *)(sbase + (ulong)k * 576);
      uint s1 = *(device const ushort *)(sbase + (ulong)(k + nsg) * 576);
      device const half4 *x0 = xb + k * 16, *x1 = xb + (k + nsg) * 16;
      a += (dot8_fp4(q0.x, x0[0], x0[1]) + dot8_fp4(q0.y, x0[2], x0[3])) * e4m3f(s0 & 255) * (1.0f / 256);
      a += (dot8_fp4(q0.z, x0[4], x0[5]) + dot8_fp4(q0.w, x0[6], x0[7])) * e4m3f(s0 >> 8) * (1.0f / 256);
      a += (dot8_fp4(q1.x, x1[0], x1[1]) + dot8_fp4(q1.y, x1[2], x1[3])) * e4m3f(s1 & 255) * (1.0f / 256);
      a += (dot8_fp4(q1.z, x1[4], x1[5]) + dot8_fp4(q1.w, x1[6], x1[7])) * e4m3f(s1 >> 8) * (1.0f / 256);
    }
    for (; k < sd.kt; k += nsg) {
      uint4 q0 = *(device const uint4 *)(base + (ulong)k * 576);
      uint s0 = *(device const ushort *)(sbase + (ulong)k * 576);
      device const half4 *x0 = xb + k * 16;
      a += (dot8_fp4(q0.x, x0[0], x0[1]) + dot8_fp4(q0.y, x0[2], x0[3])) * e4m3f(s0 & 255) * (1.0f / 256);
      a += (dot8_fp4(q0.z, x0[4], x0[5]) + dot8_fp4(q0.w, x0[6], x0[7])) * e4m3f(s0 >> 8) * (1.0f / 256);
    }
    acc = fma(a, sd.c, acc);
  }
  acc += simd_shuffle_xor(acc, 1);
  if (hh == 0) red[sg][r] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < 16) {
    float v = 0.0f;
    for (uint i = 0; i < nsg; i++) v += red[i][lane];
    v *= FP4_FOLD;
    uint o = g.yoff + rb * 16 + lane;
    if (g.flags & 4) v += Y[o];
    if (g.flags & 1) { v = max(v, 0.0f); v *= v; }
    if (g.flags & 2) Yh[o] = half(v); else Y[o] = v;
  }
}

// ---- FP8 e4m3 row-major GEMV ------------------------------------------------------------------
// One simdgroup per ROWS rows; lane reads 16 B (16 k) per row per step, a step covers 512 k.
// y[n] = scale * W[n,:].x   (flags: 2 half out, 4 accumulate)
#define FP8_ROWS 2
kernel void fp8_gemv(device const uchar *W [[buffer(0)]], device const half *X [[buffer(1)]],
                     device float *Y [[buffer(2)]], device half *Yh [[buffer(3)]],
                     constant uint4 &p [[buffer(4)]],   // N, K, flags, scale bits
                     uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint N = p.x, K = p.y;
  uint n0 = (gid * nsg + sg) * FP8_ROWS;
  if (n0 >= N) return;
  float acc[FP8_ROWS];
  for (int i = 0; i < FP8_ROWS; i++) acc[i] = 0.0f;
  device const uchar *w0 = W + (ulong)n0 * K + lane * 16;
  device const half4 *xv = (device const half4 *)(X + lane * 16);
  for (uint k = 0; k < K; k += 512) {
    half4 x0 = xv[k / 4], x1 = xv[k / 4 + 1], x2 = xv[k / 4 + 2], x3 = xv[k / 4 + 3];
    for (int i = 0; i < FP8_ROWS; i++) {
      uint4 q = *(device const uint4 *)(w0 + (ulong)i * K + k);
      acc[i] += dot4_fp8(q.x, x0) + dot4_fp8(q.y, x1) + dot4_fp8(q.z, x2) + dot4_fp8(q.w, x3);
    }
  }
  float sc = as_type<float>(p.w) * 256.0f;
  for (int i = 0; i < FP8_ROWS; i++) {
    float v = simd_sum(acc[i]) * sc;
    uint o = n0 + i;
    if (lane == 0 && o < N) {
      if (p.z & 4) v += Y[o];
      if (p.z & 2) Yh[o] = half(v); else Y[o] = v;
    }
  }
}

// ---- BF16 row-major GEMV ---------------------------------------------------------------------
// lane reads 16 B (8 k) per row per step; step covers 256 k. Router gate / latent fc1/fc2.
#define BF_ROWS 2
kernel void bf16_gemv(device const uchar *W [[buffer(0)]], device const half *X [[buffer(1)]],
                      device float *Y [[buffer(2)]], device half *Yh [[buffer(3)]],
                      constant uint4 &p [[buffer(4)]],
                      uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint N = p.x, K = p.y;
  uint n0 = (gid * nsg + sg) * BF_ROWS;
  if (n0 >= N) return;
  float acc[BF_ROWS] = {0.0f};
  device const uchar *w0 = W + (ulong)n0 * K * 2 + lane * 16;
  device const half4 *xv = (device const half4 *)(X + lane * 8);
  for (uint k = 0; k < K; k += 256) {
    float4 x0 = float4(xv[k / 4]), x1 = float4(xv[k / 4 + 1]);
    for (int i = 0; i < BF_ROWS; i++) {
      uint4 q = *(device const uint4 *)(w0 + ((ulong)i * K + k) * 2);
      float4 lo = float4(as_type<float>(q.x << 16), as_type<float>(q.y << 16), as_type<float>(q.z << 16), as_type<float>(q.w << 16));
      float4 hi = float4(as_type<float>(q.x & 0xffff0000u), as_type<float>(q.y & 0xffff0000u), as_type<float>(q.z & 0xffff0000u), as_type<float>(q.w & 0xffff0000u));
      acc[i] += dot(lo, float4(x0.x, x0.z, x1.x, x1.z)) + dot(hi, float4(x0.y, x0.w, x1.y, x1.w));
    }
  }
  float sc = as_type<float>(p.w);
  for (int i = 0; i < BF_ROWS; i++) {
    float v = simd_sum(acc[i]) * sc;
    uint o = n0 + i;
    if (lane == 0 && o < N) {
      if (p.z & 4) v += Y[o];
      if (p.z & 2) Yh[o] = half(v); else Y[o] = v;
    }
  }
}

// ---- small ops --------------------------------------------------------------------------------
// out_h = half(rmsnorm(x) * w), one threadgroup of 1024 threads. w fp32.
kernel void rmsnorm_h(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                      device half *out [[buffer(2)]], constant uint2 &p [[buffer(3)]],   // n, eps bits
                      uint tid [[thread_position_in_threadgroup]], uint tn [[threads_per_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  float s = 0.0f;
  for (uint i = tid; i < p.x; i += tn) s += x[i] * x[i];
  s = simd_sum(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint i = 0; i < (tn + 31) / 32; i++) t += part[i];
  float r = rsqrt(t / p.x + as_type<float>(p.y));
  for (uint i = tid; i < p.x; i += tn) out[i] = half(x[i] * r * w[i]);
}

// Router: s = sigmoid(logits); choose top-k of s+bias; weights = s/sum*scale. One threadgroup (E<=1024 threads).
// Writes idx[k] (uint) and wt[k] (float). Selection by repeated argmax (k=22, E=512: cheap).
kernel void router_topk(device const float *logit [[buffer(0)]], device const float *bias [[buffer(1)]],
                        device uint *idx [[buffer(2)]], device float *wt [[buffer(3)]],
                        constant uint4 &p [[buffer(4)]],   // E, k, scale bits, norm
                        uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint tn [[threads_per_threadgroup]]) {
  threadgroup float bv[32]; threadgroup uint bi[32]; threadgroup float sel_s[64]; threadgroup uint sel_i[64];
  uint E = p.x, K = p.y;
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

// Mamba2 decode, part 1: causal conv (k=4) + SiLU over xBC, dt = softplus(dt + dt_bias).
// zxbcdt fp32 [z | xBC | dt]; conv state [3][CD] (oldest first). Writes xbc (fp32, post SiLU), dts.
kernel void mamba_conv(device const float *zx [[buffer(0)]], device float *cst [[buffer(1)]],
                       device const float *cw [[buffer(2)]], device const float *cb [[buffer(3)]],
                       device float *xbc [[buffer(4)]], device const float *dtb [[buffer(5)]],
                       device float *dts [[buffer(6)]], constant uint4 &p [[buffer(7)]],  // MI, CD, NH
                       uint c [[thread_position_in_grid]]) {
  uint MI = p.x, CD = p.y, NH = p.z;
  if (c < CD) {
    float x = zx[MI + c];
    float w0 = cst[c], w1 = cst[CD + c], w2 = cst[2 * CD + c];
    float a = cb[c] + cw[c * 4] * w0 + cw[c * 4 + 1] * w1 + cw[c * 4 + 2] * w2 + cw[c * 4 + 3] * x;
    cst[c] = w1; cst[CD + c] = w2; cst[2 * CD + c] = x;
    xbc[c] = a / (1.0f + exp(-a));
  }
  if (c < NH) {
    float d = zx[MI + CD + c] + dtb[c];
    dts[c] = d > 20.0f ? d : log(1.0f + exp(d));
  }
}

// Mamba2 decode, part 2: per (head h, channel p) one simdgroup, lane owns 4 of the 128 states.
// S = S*exp(dt*A) + dt*x*B; y = S.C + D*x; then y *= silu(z) (gate before grouped norm).
kernel void mamba_ssm(device float4 *S [[buffer(0)]], device const float *xbc [[buffer(1)]],
                      device const float *dts [[buffer(2)]], device const float *A [[buffer(3)]],
                      device const float *Dp [[buffer(4)]], device const float *zx [[buffer(5)]],
                      device float *y [[buffer(6)]], constant uint4 &p [[buffer(7)]],  // NH, HD, NS, G
                      uint gid [[simdgroup_index_in_threadgroup]], uint tgi [[threadgroup_position_in_grid]],
                      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint NH = p.x, HD = p.y, NS = p.z, G = p.w;
  uint hp = tgi * nsg + gid;       // h*HD + p
  if (hp >= NH * HD) return;
  uint h = hp / HD, g = h / (NH / G);
  uint MI = NH * HD;
  float x = xbc[hp], dt = dts[h], dA = exp(dt * A[h]);
  device const float4 *B = (device const float4 *)(xbc + MI + g * NS);
  device const float4 *C = (device const float4 *)(xbc + MI + G * NS + g * NS);
  device float4 *st = S + (ulong)hp * (NS / 4);
  float acc = 0.0f;
  for (uint i = lane; i < NS / 4; i += 32) {
    float4 s = st[i] * dA + (dt * x) * B[i];
    st[i] = s;
    acc += dot(s, C[i]);
  }
  acc = simd_sum(acc);
  if (lane == 0) {
    float z = zx[hp];
    y[hp] = (acc + Dp[h] * x) * (z / (1.0f + exp(-z)));
  }
}

// Grouped RMSNorm (group gs) of y, times weight, out half. One threadgroup per group.
kernel void group_rmsnorm_h(device const float *y [[buffer(0)]], device const float *w [[buffer(1)]],
                            device half *out [[buffer(2)]], constant uint2 &p [[buffer(3)]],   // gs, eps bits
                            uint g [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                            uint tn [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  uint o = g * p.x;
  float s = 0.0f;
  for (uint i = tid; i < p.x; i += tn) s += y[o + i] * y[o + i];
  s = simd_sum(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint i = 0; i < tn / 32; i++) t += part[i];
  float r = rsqrt(t / p.x + as_type<float>(p.y));
  for (uint i = tid; i < p.x; i += tn) out[o + i] = half(y[o + i] * r * w[o + i]);
}

// GQA attention decode, NoPE, split-KV ("flash decoding"). q fp32 [NQ][128]; KV cache half [NKV][ctx][128].
// Pass 1: threadgroup (q head, time chunk of CH tokens); simdgroups stride time with an online softmax
// (lane owns 4 of 128 dims); writes partial (m, l, acc[128]) per (head, chunk). Pass 2 merges chunks.
kernel void attn_partial(device const float *q [[buffer(0)]], device const half *Kc [[buffer(1)]],
                         device const half *Vc [[buffer(2)]], device float *part [[buffer(3)]],
                         constant uint4 &p [[buffer(4)]],   // NQ, NKV, T (valid), ctx
                         constant uint &CH [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  // GQA-shared: one simdgroup = (kv head, chunk of CH tokens) for all G=16 q heads of that kv head, so
  // each K/V row is read once. Lane owns one token of a 32-token batch for QK (q in threadgroup memory),
  // and 4 of 128 dims for PV (probabilities broadcast with simd_shuffle).
  constexpr uint G = 16;
  threadgroup float4 qs[G][32];
  uint NQ = p.x, NKV = p.y, T = p.z, CTX = p.w, kv = tg.x, c = tg.y * nsg + sg;
  uint tid = sg * 32 + lane;
  for (uint i = tid; i < G * 32; i += nsg * 32) qs[i / 32][i % 32] = ((device const float4 *)(q + (kv * G) * 128))[i] * rsqrt(128.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint nch = (T + CH - 1) / CH;
  if (c >= nch) return;
  device const half4 *Kb = (device const half4 *)(Kc + (ulong)kv * CTX * 128);
  device const half4 *Vb = (device const half4 *)(Vc + (ulong)kv * CTX * 128);
  float m[G], l[G]; float4 acc[G];
  for (uint h = 0; h < G; h++) { m[h] = -INFINITY; l[h] = 0.0f; acc[h] = 0.0f; }
  uint t1 = min(T, (c + 1) * CH);
  for (uint t0 = c * CH; t0 < t1; t0 += 32) {
    uint t = t0 + lane; bool ok = t < t1;
    float s[G];
    for (uint h = 0; h < G; h++) s[h] = 0.0f;
    if (ok) {
      device const half4 *kr = Kb + t * 32;
      for (uint d = 0; d < 32; d++) {
        float4 kk = float4(kr[d]);
        for (uint h = 0; h < G; h++) s[h] = fma(kk.x, qs[h][d].x, fma(kk.y, qs[h][d].y, fma(kk.z, qs[h][d].z, fma(kk.w, qs[h][d].w, s[h]))));
      }
    }
    for (uint h = 0; h < G; h++) {
      float sv = ok ? s[h] : -INFINITY;
      float mn = max(m[h], simd_max(sv));
      float f = exp(m[h] - mn);
      s[h] = ok ? exp(sv - mn) : 0.0f;
      l[h] = l[h] * f + simd_sum(s[h]);
      acc[h] *= f; m[h] = mn;
    }
    uint nb = min(32u, t1 - t0);
    for (uint j = 0; j < nb; j++) {
      float4 v = float4(Vb[(t0 + j) * 32 + lane]);
      for (uint h = 0; h < G; h++) acc[h] = fma(simd_shuffle(s[h], j), v, acc[h]);
    }
  }
  uint mc = (CTX + CH - 1) / CH;
  for (uint h = 0; h < G; h++) {
    device float *o = part + ((ulong)(kv * G + h) * mc + c) * 132;
    if (lane == 0) { o[0] = m[h]; o[1] = l[h]; }
    ((device float4 *)(o + 4))[lane] = acc[h];
  }
}
kernel void attn_merge(device const float *part [[buffer(0)]], device half *out [[buffer(1)]],
                       constant uint4 &p [[buffer(2)]], constant uint &CH [[buffer(3)]],
                       uint hq [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]]) {
  uint T = p.z, CTX = p.w, nch = (T + CH - 1) / CH, mc = (CTX + CH - 1) / CH;
  device const float *b = part + (ulong)hq * mc * 132;
  float M = -INFINITY;
  for (uint c = 0; c < nch; c++) M = max(M, b[c * 132]);
  float L = 0.0f, a = 0.0f;
  for (uint c = 0; c < nch; c++) { float f = exp(b[c * 132] - M); L += b[c * 132 + 1] * f; a += b[c * 132 + 4 + d] * f; }
  out[hq * 128 + d] = half(a / L);
}

// Append k,v (fp32) at position t into the half caches. NKV*128 threads.
kernel void kv_append(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                      device half *Kc [[buffer(2)]], device half *Vc [[buffer(3)]],
                      constant uint2 &p [[buffer(4)]], uint i [[thread_position_in_grid]]) {   // t, ctx
  uint kv = i / 128, d = i % 128;
  ulong o = ((ulong)kv * p.y + p.x) * 128 + d;
  Kc[o] = half(k[i]); Vc[o] = half(v[i]);
}

// misc elementwise
kernel void f32_to_h(device const float *x [[buffer(0)]], device half *y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] = half(x[i]); }
kernel void add_f32(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], uint i [[thread_position_in_grid]]) { x[i] += y[i]; }

// GPU-side MoE segment tables (no CPU round trip for the router): from top-k idx/wt and per-expert
// tables tab[e] = (up byte offset, down byte offset) and gs[e] = (up global scale, down global scale),
// write up groups (k groups x 1 seg, relu2 -> half h[j]) and the down group (1 group x k segs).
// segs[0..k) = up, segs[k..2k) = down; grps[0..k) = up, grps[k] = down.
struct MoeP { uint k, I, L, dflags; ulong boff; };
kernel void moe_segs(device const ulong2 *tab [[buffer(0)]], device const float2 *gs [[buffer(1)]],
                     device const uint *idx [[buffer(2)]], device const float *wt [[buffer(3)]],
                     device NvSeg *segs [[buffer(4)]], device NvGrp *grps [[buffer(5)]],
                     constant MoeP &p [[buffer(6)]], uint j [[thread_position_in_grid]]) {
  if (j >= p.k) return;
  uint e = idx[j];
  ulong2 t = tab[e]; float2 g = gs[e];
  segs[j] = NvSeg{t.x + p.boff, 0u, p.L / 64, g.x, 0u};
  segs[p.k + j] = NvSeg{t.y + p.boff, j * p.I, p.I / 64, g.y * wt[j], 0u};
  grps[j] = NvGrp{j, j + 1, j * p.I, 3u};
  if (j == 0) grps[p.k] = NvGrp{p.k, 2 * p.k, 0u, p.dflags};
}
