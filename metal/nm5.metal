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
                        uint tid [[thread_position_in_threadgroup]], uint tn [[threads_per_threadgroup]]) {
  // Rank selection (same order as repeated argmax: descending key, ties by lower index): one barrier
  // instead of 3 per selected expert (was ~27 us per layer, on the MoE critical path).
  threadgroup float4 keys[256]; threadgroup float sel_s[64]; threadgroup uint sel_i[64];
  uint E = p.x, K = p.y;
  float s = tid < E ? 1.0f / (1.0f + exp(-logit[tid])) : 0.0f;
  float key = tid < E ? s + bias[tid] : -INFINITY;
  ((threadgroup float *)keys)[tid] = key;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < E) {
    uint rank = 0, n4 = tn / 4;
    for (uint i = 0; i < n4; i++) {
      float4 k4 = keys[i]; uint b = i * 4;
      rank += (k4.x > key || (k4.x == key && b < tid)) + (k4.y > key || (k4.y == key && b + 1 < tid))
            + (k4.z > key || (k4.z == key && b + 2 < tid)) + (k4.w > key || (k4.w == key && b + 3 < tid));
    }
    if (rank < K) { sel_i[rank] = tid; sel_s[rank] = s; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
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
  // GQA: threadgroup = (kv head, chunk of CH tokens); its 4 simdgroups each take 4 of the 16 q heads
  // sharing that kv head (K/V rows re-read from L1 only). Lane owns one token of a 32-token batch for
  // QK (q in threadgroup memory) and 4 of 128 dims for PV (probabilities broadcast via simd_shuffle).
  constexpr uint HG = 4;
  threadgroup float4 qs[16][32];
  uint NQ = p.x, NKV = p.y, T = p.z, CTX = p.w, kv = tg.x, c = tg.y;
  uint G = NQ / NKV, tid = sg * 32 + lane;
  for (uint i = tid; i < G * 32; i += nsg * 32) qs[i / 32][i % 32] = ((device const float4 *)(q + (kv * G) * 128))[i] * rsqrt(128.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint h0 = sg * HG;
  device const half4 *Kb = (device const half4 *)(Kc + (ulong)kv * CTX * 128);
  device const half4 *Vb = (device const half4 *)(Vc + (ulong)kv * CTX * 128);
  float m[HG], l[HG]; float4 acc[HG];
  for (uint h = 0; h < HG; h++) { m[h] = -INFINITY; l[h] = 0.0f; acc[h] = 0.0f; }
  uint t1 = min(T, (c + 1) * CH);
  for (uint t0 = c * CH; t0 < t1; t0 += 32) {
    uint t = t0 + lane; bool ok = t < t1;
    float s[HG] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (ok) {
      device const half4 *kr = Kb + t * 32;
      for (uint d = 0; d < 32; d++) {
        float4 kk = float4(kr[d]);
        for (uint h = 0; h < HG; h++) s[h] += dot(kk, qs[h0 + h][d]);
      }
    }
    for (uint h = 0; h < HG; h++) {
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
      for (uint h = 0; h < HG; h++) acc[h] = fma(simd_shuffle(s[h], j), v, acc[h]);
    }
  }
  uint mc = (CTX + CH - 1) / CH;
  for (uint h = 0; h < HG; h++) {
    device float *o = part + ((ulong)(kv * G + h0 + h) * mc + c) * 132;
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

// =============================================================================================
// Phase 3 (multi-row): M rows share one weight pass (MTP verify T=2, batched prefill T<=8).
// X rows are half [M][ldx], Y rows [M][ldy]. M=1 keeps the tuned kernels above.
// =============================================================================================
struct RowP { uint N, K, flags; float scale; uint ldx, ldy, _a, _b; };

// fp8: decode the 16 weight bytes once, dot with M x rows.
template <int M>
kernel void fp8_gemv_m(device const uchar *W [[buffer(0)]], device const half *X [[buffer(1)]],
                       device float *Y [[buffer(2)]], device half *Yh [[buffer(3)]], constant RowP &p [[buffer(4)]],
                       uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint N = p.N, K = p.K;
  uint n0 = (gid * nsg + sg) * 2;
  if (n0 >= N) return;
  float acc[2][M];
  for (int i = 0; i < 2; i++) for (int m = 0; m < M; m++) acc[i][m] = 0.0f;
  device const uchar *w0 = W + (ulong)n0 * K + lane * 16;
  for (uint k = 0; k < K; k += 512) {
    float2 d[2][8];
    for (int i = 0; i < 2; i++) {
      uint4 q = *(device const uint4 *)(w0 + (ulong)i * K + k);
      d[i][0] = fp8pair(q.x); d[i][1] = fp8pair(q.x >> 8); d[i][2] = fp8pair(q.y); d[i][3] = fp8pair(q.y >> 8);
      d[i][4] = fp8pair(q.z); d[i][5] = fp8pair(q.z >> 8); d[i][6] = fp8pair(q.w); d[i][7] = fp8pair(q.w >> 8);
    }
    for (int m = 0; m < M; m++) {
      device const half4 *xv = (device const half4 *)(X + m * p.ldx + k + lane * 16);
      float4 x0 = float4(xv[0]), x1 = float4(xv[1]), x2 = float4(xv[2]), x3 = float4(xv[3]);
      for (int i = 0; i < 2; i++) {
        float2 s = d[i][0] * x0.xz; s = fma(d[i][1], x0.yw, s);
        s = fma(d[i][2], x1.xz, s); s = fma(d[i][3], x1.yw, s);
        s = fma(d[i][4], x2.xz, s); s = fma(d[i][5], x2.yw, s);
        s = fma(d[i][6], x3.xz, s); s = fma(d[i][7], x3.yw, s);
        acc[i][m] += s.x + s.y;
      }
    }
  }
  float sc = p.scale * 256.0f;
  for (int i = 0; i < 2; i++) for (int m = 0; m < M; m++) {
    float v = simd_sum(acc[i][m]) * sc;
    uint o = m * p.ldy + n0 + i;
    if (lane == 0 && n0 + i < N) {
      if (p.flags & 4) v += Y[o];
      if (p.flags & 1) { v = max(v, 0.0f); v *= v; }
      if (p.flags & 2) Yh[o] = half(v); else Y[o] = v;
    }
  }
}
template [[host_name("fp8_gemv_m1")]] kernel void fp8_gemv_m<1>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("fp8_gemv_m2")]] kernel void fp8_gemv_m<2>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("fp8_gemv_m4")]] kernel void fp8_gemv_m<4>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("fp8_gemv_m8")]] kernel void fp8_gemv_m<8>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("fp8_gemv_m16")]] kernel void fp8_gemv_m<16>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);

template <int M>
kernel void bf16_gemv_m(device const uchar *W [[buffer(0)]], device const half *X [[buffer(1)]],
                        device float *Y [[buffer(2)]], device half *Yh [[buffer(3)]], constant RowP &p [[buffer(4)]],
                        uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint N = p.N, K = p.K;
  uint n0 = (gid * nsg + sg) * 2;
  if (n0 >= N) return;
  float acc[2][M];
  for (int i = 0; i < 2; i++) for (int m = 0; m < M; m++) acc[i][m] = 0.0f;
  device const uchar *w0 = W + (ulong)n0 * K * 2 + lane * 16;
  for (uint k = 0; k < K; k += 256) {
    float4 lo[2], hi[2];
    for (int i = 0; i < 2; i++) {
      uint4 q = *(device const uint4 *)(w0 + ((ulong)i * K + k) * 2);
      lo[i] = float4(as_type<float>(q.x << 16), as_type<float>(q.y << 16), as_type<float>(q.z << 16), as_type<float>(q.w << 16));
      hi[i] = float4(as_type<float>(q.x & 0xffff0000u), as_type<float>(q.y & 0xffff0000u), as_type<float>(q.z & 0xffff0000u), as_type<float>(q.w & 0xffff0000u));
    }
    for (int m = 0; m < M; m++) {
      device const half4 *xv = (device const half4 *)(X + m * p.ldx + k + lane * 8);
      float4 x0 = float4(xv[0]), x1 = float4(xv[1]);
      float4 xe = float4(x0.x, x0.z, x1.x, x1.z), xo = float4(x0.y, x0.w, x1.y, x1.w);
      for (int i = 0; i < 2; i++) acc[i][m] += dot(lo[i], xe) + dot(hi[i], xo);
    }
  }
  for (int i = 0; i < 2; i++) for (int m = 0; m < M; m++) {
    float v = simd_sum(acc[i][m]) * p.scale;
    uint o = m * p.ldy + n0 + i;
    if (lane == 0 && n0 + i < N) {
      if (p.flags & 4) v += Y[o];
      if (p.flags & 1) { v = max(v, 0.0f); v *= v; }
      if (p.flags & 2) Yh[o] = half(v); else Y[o] = v;
    }
  }
}
template [[host_name("bf16_gemv_m1")]] kernel void bf16_gemv_m<1>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("bf16_gemv_m2")]] kernel void bf16_gemv_m<2>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("bf16_gemv_m4")]] kernel void bf16_gemv_m<4>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("bf16_gemv_m8")]] kernel void bf16_gemv_m<8>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("bf16_gemv_m16")]] kernel void bf16_gemv_m<16>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);

// nvfp4 dense, M rows (one segment, one group): tile decoded once per lane.
template <int M>
kernel void nvfp4_gemv_m(device const uchar *W [[buffer(0)]], device const half *X [[buffer(1)]],
                         device float *Y [[buffer(2)]], device half *Yh [[buffer(3)]], constant RowP &p [[buffer(4)]],
                         uint rb [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8][M][16];
  uint r = lane >> 1, hh = lane & 1, kt = p.K / 64;
  device const uchar *base = W + (ulong)rb * kt * 576 + r * 32 + hh * 16;
  device const uchar *sbase = W + (ulong)rb * kt * 576 + 512 + r * 4 + hh * 2;
  float a[M];
  for (int m = 0; m < M; m++) a[m] = 0.0f;
  for (uint k = sg; k < kt; k += nsg) {
    uint4 q = *(device const uint4 *)(base + (ulong)k * 576);
    uint s = *(device const ushort *)(sbase + (ulong)k * 576);
    float sc0 = e4m3f(s & 255) * (1.0f / 256), sc1 = e4m3f(s >> 8) * (1.0f / 256);
    float2 d[4][4];
    uint qq[4] = {q.x, q.y, q.z, q.w};
    for (int j = 0; j < 4; j++) { d[j][0] = fp4pair(qq[j]) * (j < 2 ? sc0 : sc1); d[j][1] = fp4pair(qq[j] >> 4) * (j < 2 ? sc0 : sc1);
                                  d[j][2] = fp4pair(qq[j] >> 8) * (j < 2 ? sc0 : sc1); d[j][3] = fp4pair(qq[j] >> 12) * (j < 2 ? sc0 : sc1); }
    for (int m = 0; m < M; m++) {
      device const half4 *x0 = (device const half4 *)(X + m * p.ldx + k * 64 + hh * 32);
      float2 s2 = 0.0f;
      for (int j = 0; j < 4; j++) {
        float4 xa = float4(x0[2 * j]), xb = float4(x0[2 * j + 1]);
        s2 = fma(d[j][0], float2(xa.x, xb.x), s2); s2 = fma(d[j][1], float2(xa.y, xb.y), s2);
        s2 = fma(d[j][2], float2(xa.z, xb.z), s2); s2 = fma(d[j][3], float2(xa.w, xb.w), s2);
      }
      a[m] += s2.x + s2.y;
    }
  }
  for (int m = 0; m < M; m++) { float v = a[m] + simd_shuffle_xor(a[m], 1); if (hh == 0) red[sg][m][r] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint t = sg * 32 + lane;
  if (t < 16 * M) {
    uint m = t / 16, rr = t % 16;
    float v = 0.0f;
    for (uint i = 0; i < nsg; i++) v += red[i][m][rr];
    v *= FP4_FOLD * p.scale;
    uint o = m * p.ldy + rb * 16 + rr;
    if (p.flags & 4) v += Y[o];
    if (p.flags & 1) { v = max(v, 0.0f); v *= v; }
    if (p.flags & 2) Yh[o] = half(v); else Y[o] = v;
  }
}
template [[host_name("nvfp4_gemv_m1")]] kernel void nvfp4_gemv_m<1>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("nvfp4_gemv_m2")]] kernel void nvfp4_gemv_m<2>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("nvfp4_gemv_m4")]] kernel void nvfp4_gemv_m<4>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("nvfp4_gemv_m8")]] kernel void nvfp4_gemv_m<8>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("nvfp4_gemv_m16")]] kernel void nvfp4_gemv_m<16>(device const uchar *, device const half *, device float *, device half *, constant RowP &, uint, uint, uint, uint);

// RMSNorm over rows: tg = row. flags 1: f32 out (else half). ldx/ldo row strides (elements).
kernel void rmsnorm_rows(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                         device half *oh [[buffer(2)]], device float *of [[buffer(3)]],
                         constant uint4 &p [[buffer(4)]],   // n, eps bits, ldx, ldo
                         constant uint &flags [[buffer(5)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                         uint tn [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device const float *xr = x + row * p.z;
  float s = 0.0f;
  for (uint i = tid; i < p.x; i += tn) s += xr[i] * xr[i];
  s = simd_sum(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint i = 0; i < (tn + 31) / 32; i++) t += part[i];
  float r = rsqrt(t / p.x + as_type<float>(p.y));
  if (flags & 1) for (uint i = tid; i < p.x; i += tn) of[row * p.w + i] = xr[i] * r * w[i];
  else for (uint i = tid; i < p.x; i += tn) oh[row * p.w + i] = half(xr[i] * r * w[i]);
}

// group RMSNorm rows: grid (groups, rows); y/out row stride n.
kernel void group_rmsnorm_rows(device const float *y [[buffer(0)]], device const float *w [[buffer(1)]],
                               device half *out [[buffer(2)]], constant uint4 &p [[buffer(3)]],   // gs, eps, n
                               uint2 g [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                               uint2 tn2 [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  uint tid = tid2.x, tn = tn2.x;
  uint o = g.y * p.z + g.x * p.x, wo = g.x * p.x;
  float s = 0.0f;
  for (uint i = tid; i < p.x; i += tn) s += y[o + i] * y[o + i];
  s = simd_sum(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint i = 0; i < tn / 32; i++) t += part[i];
  float r = rsqrt(t / p.x + as_type<float>(p.y));
  for (uint i = tid; i < p.x; i += tn) out[o + i] = half(y[o + i] * r * w[wo + i]);
}

// Embedding gather: x[t][:] = bf16 E[tok[t]][:]. grid (H/256 tgs of 256, T)
kernel void embed_gather(device const ushort *E [[buffer(0)]], device const uint *tok [[buffer(1)]],
                         device float *x [[buffer(2)]], constant uint &H [[buffer(3)]],
                         uint2 gp [[thread_position_in_grid]]) {
  x[gp.y * H + gp.x] = as_type<float>(uint(E[(ulong)tok[gp.y] * H + gp.x]) << 16);
}

// Argmax per row (first max index). tg = row, 1024 threads.
kernel void argmax_rows(device const float *lg [[buffer(0)]], device uint *out [[buffer(1)]],
                        constant uint &V [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]], uint tn [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32]; threadgroup uint bi[32];
  device const float *r = lg + (ulong)row * V;
  float b = -INFINITY; uint bix = 0;
  for (uint i = tid; i < V; i += tn) { float v = r[i]; if (v > b) { b = v; bix = i; } }
  float m = simd_max(b);
  uint c = simd_min(b == m ? bix : 0xffffffffu);
  if (lane == 0) { bv[sg] = m; bi[sg] = c; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float best = -INFINITY; uint ix = 0;
    for (uint i = 0; i < tn / 32; i++) if (bv[i] > best || (bv[i] == best && bi[i] < ix)) { best = bv[i]; ix = bi[i]; }
    out[row] = ix;
  }
}

// Mamba conv over T rows (sequential in time, window in registers). Thread = channel.
// State read from cin; after row ck (if < T) written to cck; final state to cout.
struct ConvP { uint MI, CD, NH, T, IP, ck, ck2, _p; };
kernel void mamba_conv_rows(device const float *zx [[buffer(0)]], device const float *cin [[buffer(1)]],
                            device float *cout [[buffer(2)]], device float *cck [[buffer(3)]],
                            device const float *cw [[buffer(4)]], device const float *cb [[buffer(5)]],
                            device float *xbc [[buffer(6)]], device const float *dtb [[buffer(7)]],
                            device float *dts [[buffer(8)]], constant ConvP &p [[buffer(9)]],
                            device float *cck2 [[buffer(10)]], uint c [[thread_position_in_grid]]) {
  uint CD = p.CD;
  if (c < CD) {
    float w0 = cin[c], w1 = cin[CD + c], w2 = cin[2 * CD + c];
    float4 k = float4(cw[c * 4], cw[c * 4 + 1], cw[c * 4 + 2], cw[c * 4 + 3]);
    float bb = cb[c];
    for (uint t = 0; t < p.T; t++) {
      float x = zx[t * p.IP + p.MI + c];
      float a = bb + k.x * w0 + k.y * w1 + k.z * w2 + k.w * x;
      w0 = w1; w1 = w2; w2 = x;
      xbc[t * CD + c] = a / (1.0f + exp(-a));
      if (t == p.ck) { cck[c] = w0; cck[CD + c] = w1; cck[2 * CD + c] = w2; }
      if (t == p.ck2) { cck2[c] = w0; cck2[CD + c] = w1; cck2[2 * CD + c] = w2; }
    }
    cout[c] = w0; cout[CD + c] = w1; cout[2 * CD + c] = w2;
  }
  if (c < p.NH) for (uint t = 0; t < p.T; t++) {
    float d = zx[t * p.IP + p.MI + CD + c] + dtb[c];
    dts[t * p.NH + c] = d > 20.0f ? d : log(1.0f + exp(d));
  }
}

// Mamba SSM over T rows: simdgroup per (h,p), lane holds 4 of 128 states in a register across rows.
struct SsmP { uint NH, HD, G, T, IP, CD, ck, ck2; };
kernel void mamba_ssm_rows(device const float4 *Sin [[buffer(0)]], device float4 *Sout [[buffer(1)]],
                           device float4 *Sck [[buffer(2)]], device const float *xbc [[buffer(3)]],
                           device const float *dts [[buffer(4)]], device const float *A [[buffer(5)]],
                           device const float *Dp [[buffer(6)]], device const float *zx [[buffer(7)]],
                           device float *y [[buffer(8)]], constant SsmP &p [[buffer(9)]], device float4 *Sck2 [[buffer(10)]],
                           uint gid [[simdgroup_index_in_threadgroup]], uint tgi [[threadgroup_position_in_grid]],
                           uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint NH = p.NH, HD = p.HD, G = p.G, MI = NH * HD;
  uint hp = tgi * nsg + gid;
  if (hp >= MI) return;
  uint h = hp / HD, g = h / (NH / G);
  ulong si = (ulong)hp * 32 + lane;     // NS = 128 = 32 lanes x float4
  float4 s = Sin[si];
  float Ah = A[h], Dh = Dp[h];
  for (uint t = 0; t < p.T; t++) {
    device const float *xr = xbc + t * p.CD;
    float x = xr[hp], dt = dts[t * NH + h], dA = exp(dt * Ah);
    float4 B = ((device const float4 *)(xr + MI + g * 128))[lane];
    float4 C = ((device const float4 *)(xr + MI + G * 128 + g * 128))[lane];
    s = s * dA + (dt * x) * B;
    float acc = simd_sum(dot(s, C));
    if (lane == 0) { float z = zx[t * p.IP + hp]; y[t * MI + hp] = (acc + Dh * x) * (z / (1.0f + exp(-z))); }
    if (t == p.ck) Sck[si] = s;
    if (t == p.ck2) Sck2[si] = s;
  }
  Sout[si] = s;
}

// P: prefill variant of mamba_ssm_rows: one simdgroup owns CH consecutive channels of one head, so B/C/dt are
// read once per CH channels (the per-channel kernel re-reads 1 KiB of B/C per channel per token; that, not math, was
// the cost). Same math per channel; not bit-exact (compiler contracts differently): gate KL 0.00048, pass.
template <int CH>
kernel void mamba_ssm_rows_c(device const float4 *Sin [[buffer(0)]], device float4 *Sout [[buffer(1)]],
                             device float4 *Sck [[buffer(2)]], device const float *xbc [[buffer(3)]],
                             device const float *dts [[buffer(4)]], device const float *A [[buffer(5)]],
                             device const float *Dp [[buffer(6)]], device const float *zx [[buffer(7)]],
                             device float *y [[buffer(8)]], constant SsmP &p [[buffer(9)]], device float4 *Sck2 [[buffer(10)]],
                             uint gid [[simdgroup_index_in_threadgroup]], uint tgi [[threadgroup_position_in_grid]],
                             uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint NH = p.NH, HD = p.HD, G = p.G, MI = NH * HD;
  uint hp0 = (tgi * nsg + gid) * CH;
  if (hp0 >= MI) return;
  uint h = hp0 / HD, g = h / (NH / G);
  float4 s[CH];
  for (int c = 0; c < CH; c++) s[c] = Sin[(ulong)(hp0 + c) * 32 + lane];
  float Ah = A[h], Dh = Dp[h];
  // software pipelined: step t+1's inputs are loaded before step t's dependent chain
  device const float *xr = xbc;
  float dtn = dts[h], xn = lane < CH ? xr[hp0 + lane] : 0.f, zn = lane < CH ? zx[hp0 + lane] : 0.f;
  float4 Bn = ((device const float4 *)(xr + MI + g * 128))[lane], Cn = ((device const float4 *)(xr + MI + G * 128 + g * 128))[lane];
  for (uint t = 0; t < p.T; t++) {
    float dt = dtn, xl = xn, zl = zn, out = 0.f; float4 B = Bn, C = Cn;
    if (t + 1 < p.T) {
      xr = xbc + (t + 1) * p.CD; dtn = dts[(t + 1) * NH + h];
      xn = lane < CH ? xr[hp0 + lane] : 0.f; zn = lane < CH ? zx[(t + 1) * p.IP + hp0 + lane] : 0.f;
      Bn = ((device const float4 *)(xr + MI + g * 128))[lane]; Cn = ((device const float4 *)(xr + MI + G * 128 + g * 128))[lane];
    }
    float dA = exp(dt * Ah);
    for (int c = 0; c < CH; c++) {
      float x = simd_broadcast(xl, c);
      s[c] = s[c] * dA + (dt * x) * B;
      float acc = simd_sum(dot(s[c], C));
      if (lane == (uint)c) out = acc + Dh * x;
    }
    if (lane < CH) y[t * MI + hp0 + lane] = out * (zl / (1.0f + exp(-zl)));
    if (t == p.ck) for (int c = 0; c < CH; c++) Sck[(ulong)(hp0 + c) * 32 + lane] = s[c];
    if (t == p.ck2) for (int c = 0; c < CH; c++) Sck2[(ulong)(hp0 + c) * 32 + lane] = s[c];
  }
  for (int c = 0; c < CH; c++) Sout[(ulong)(hp0 + c) * 32 + lane] = s[c];
}
#define SSMC(n) template [[host_name("mamba_ssm_rows_c" #n)]] kernel void mamba_ssm_rows_c<n>(device const float4 *, device float4 *, device float4 *, \
  device const float *, device const float *, device const float *, device const float *, device const float *, device float *, constant SsmP &, device float4 *, uint, uint, uint, uint);
SSMC(4) SSMC(8) SSMC(16)

// KV append T rows at t0..t0+T-1; k/v rows [T][NKV*128]. grid T*NKV*128.
kernel void kv_append_rows(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                           device half *Kc [[buffer(2)]], device half *Vc [[buffer(3)]],
                           constant uint4 &p [[buffer(4)]], uint i [[thread_position_in_grid]]) {   // t0, ctx, nkv
  uint per = p.z * 128, t = i / per, j = i % per, kv = j / 128, d = j % 128;
  ulong o = ((ulong)kv * p.y + p.x + t) * 128 + d;
  Kc[o] = half(k[i]); Vc[o] = half(v[i]);
}


// bf16 GEMV with fp32 activations (router gate: top-k selection is sensitive to fp16 input rounding).
template <int M>
kernel void bf16_gemv_xf(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                         device float *Y [[buffer(2)]], device half *Yh [[buffer(3)]], constant RowP &p [[buffer(4)]],
                         uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint N = p.N, K = p.K;
  uint n0 = (gid * nsg + sg) * 2;
  if (n0 >= N) return;
  float acc[2][M];
  for (int i = 0; i < 2; i++) for (int m = 0; m < M; m++) acc[i][m] = 0.0f;
  device const uchar *w0 = W + (ulong)n0 * K * 2 + lane * 16;
  for (uint k = 0; k < K; k += 256) {
    float4 lo[2], hi[2];
    for (int i = 0; i < 2; i++) {
      uint4 q = *(device const uint4 *)(w0 + ((ulong)i * K + k) * 2);
      lo[i] = float4(as_type<float>(q.x << 16), as_type<float>(q.y << 16), as_type<float>(q.z << 16), as_type<float>(q.w << 16));
      hi[i] = float4(as_type<float>(q.x & 0xffff0000u), as_type<float>(q.y & 0xffff0000u), as_type<float>(q.z & 0xffff0000u), as_type<float>(q.w & 0xffff0000u));
    }
    for (int m = 0; m < M; m++) {
      device const float4 *xv = (device const float4 *)(X + m * p.ldx + k + lane * 8);
      float4 x0 = xv[0], x1 = xv[1];
      float4 xe = float4(x0.x, x0.z, x1.x, x1.z), xo = float4(x0.y, x0.w, x1.y, x1.w);
      for (int i = 0; i < 2; i++) acc[i][m] += dot(lo[i], xe) + dot(hi[i], xo);
    }
  }
  for (int i = 0; i < 2; i++) for (int m = 0; m < M; m++) {
    float v = simd_sum(acc[i][m]) * p.scale;
    uint o = m * p.ldy + n0 + i;
    if (lane == 0 && n0 + i < N) { if (p.flags & 4) v += Y[o]; Y[o] = v; }
  }
}
template [[host_name("bf16_gemv_xf1")]] kernel void bf16_gemv_xf<1>(device const uchar *, device const float *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("bf16_gemv_xf2")]] kernel void bf16_gemv_xf<2>(device const uchar *, device const float *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("bf16_gemv_xf4")]] kernel void bf16_gemv_xf<4>(device const uchar *, device const float *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("bf16_gemv_xf8")]] kernel void bf16_gemv_xf<8>(device const uchar *, device const float *, device float *, device half *, constant RowP &, uint, uint, uint, uint);
template [[host_name("bf16_gemv_xf16")]] kernel void bf16_gemv_xf<16>(device const uchar *, device const float *, device float *, device half *, constant RowP &, uint, uint, uint, uint);

// ---- routed MoE over T rows reading each selected expert once (union of the rows' top-k) ----------
// Segment s: weights at woff, x rows at X + xoff + m*xs (m < T), coefficient coef[s*M + m].
struct SegM { ulong woff; uint xoff, kt, xs, _p; };
struct SegP { uint T, ys, _a, _b; };
template <int M>
kernel void nvfp4_seg_m(device const uchar *W [[buffer(0)]], device const half *X [[buffer(1)]],
                        device float *Y [[buffer(2)]], device half *Yh [[buffer(3)]],
                        device const SegM *segs [[buffer(4)]], device const NvGrp *grps [[buffer(5)]],
                        device const float *coef [[buffer(6)]], constant SegP &p [[buffer(7)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8][M][16];
  NvGrp g = grps[tg.y];
  if (g.seg0 >= g.seg1) return;
  uint rb = tg.x, r = lane >> 1, hh = lane & 1, T = p.T;
  float acc[M];
  for (int m = 0; m < M; m++) acc[m] = 0.0f;
  for (uint si = g.seg0; si < g.seg1; si++) {
    SegM sd = segs[si];
    device const uchar *base = W + sd.woff + (ulong)rb * sd.kt * 576 + r * 32 + hh * 16;
    device const uchar *sbase = W + sd.woff + (ulong)rb * sd.kt * 576 + 512 + r * 4 + hh * 2;
    // Same per-row arithmetic as nvfp4_gemv ((sum w.x) * tile scale, 2 tiles in flight per lane): a row that
    // did not select this expert costs nothing, so a sparse union reads each expert once at GEMV speed.
    float a[M]; bool on[M];
    for (int m = 0; m < M; m++) { a[m] = 0.0f; on[m] = (uint)m < T && coef[si * M + m] != 0.0f; }
    device const half4 *xb = (device const half4 *)(X + sd.xoff + hh * 32);
    uint k = sg;
    for (; k + nsg < sd.kt; k += 2 * nsg) {
      uint4 q0 = *(device const uint4 *)(base + (ulong)k * 576);
      uint4 q1 = *(device const uint4 *)(base + (ulong)(k + nsg) * 576);
      uint s0 = *(device const ushort *)(sbase + (ulong)k * 576);
      uint s1 = *(device const ushort *)(sbase + (ulong)(k + nsg) * 576);
      float c00 = e4m3f(s0 & 255) * (1.0f / 256), c01 = e4m3f(s0 >> 8) * (1.0f / 256);
      float c10 = e4m3f(s1 & 255) * (1.0f / 256), c11 = e4m3f(s1 >> 8) * (1.0f / 256);
      for (int m = 0; m < M; m++) {
        if (!on[m]) continue;
        device const half4 *x0 = xb + m * (sd.xs / 4) + k * 16, *x1 = xb + m * (sd.xs / 4) + (k + nsg) * 16;
        a[m] += (dot8_fp4(q0.x, x0[0], x0[1]) + dot8_fp4(q0.y, x0[2], x0[3])) * c00;
        a[m] += (dot8_fp4(q0.z, x0[4], x0[5]) + dot8_fp4(q0.w, x0[6], x0[7])) * c01;
        a[m] += (dot8_fp4(q1.x, x1[0], x1[1]) + dot8_fp4(q1.y, x1[2], x1[3])) * c10;
        a[m] += (dot8_fp4(q1.z, x1[4], x1[5]) + dot8_fp4(q1.w, x1[6], x1[7])) * c11;
      }
    }
    for (; k < sd.kt; k += nsg) {
      uint4 q0 = *(device const uint4 *)(base + (ulong)k * 576);
      uint s0 = *(device const ushort *)(sbase + (ulong)k * 576);
      float c00 = e4m3f(s0 & 255) * (1.0f / 256), c01 = e4m3f(s0 >> 8) * (1.0f / 256);
      for (int m = 0; m < M; m++) {
        if (!on[m]) continue;
        device const half4 *x0 = xb + m * (sd.xs / 4) + k * 16;
        a[m] += (dot8_fp4(q0.x, x0[0], x0[1]) + dot8_fp4(q0.y, x0[2], x0[3])) * c00;
        a[m] += (dot8_fp4(q0.z, x0[4], x0[5]) + dot8_fp4(q0.w, x0[6], x0[7])) * c01;
      }
    }
    for (int m = 0; m < M; m++) acc[m] = fma(a[m], coef[si * M + m], acc[m]);
  }
  for (int m = 0; m < M; m++) { float v = acc[m] + simd_shuffle_xor(acc[m], 1); if (hh == 0) red[sg][m][r] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint t = sg * 32 + lane;
  if (t < 16 * M && t / 16 < T) {
    uint m = t / 16, rr = t % 16;
    float v = 0.0f;
    for (uint i = 0; i < nsg; i++) v += red[i][m][rr];
    v *= FP4_FOLD;
    uint o = g.yoff + m * p.ys + rb * 16 + rr;
    if (g.flags & 4) v += Y[o];
    if (g.flags & 1) { v = max(v, 0.0f); v *= v; }
    if (g.flags & 2) Yh[o] = half(v); else Y[o] = v;
  }
}
template [[host_name("nvfp4_seg_m2")]] kernel void nvfp4_seg_m<2>(device const uchar *, device const half *, device float *, device half *, device const SegM *, device const NvGrp *, device const float *, constant SegP &, uint2, uint, uint, uint);
template [[host_name("nvfp4_seg_m4")]] kernel void nvfp4_seg_m<4>(device const uchar *, device const half *, device float *, device half *, device const SegM *, device const NvGrp *, device const float *, constant SegP &, uint2, uint, uint, uint);
template [[host_name("nvfp4_seg_m8")]] kernel void nvfp4_seg_m<8>(device const uchar *, device const half *, device float *, device half *, device const SegM *, device const NvGrp *, device const float *, constant SegP &, uint2, uint, uint, uint);
template [[host_name("nvfp4_seg_m16")]] kernel void nvfp4_seg_m<16>(device const uchar *, device const half *, device float *, device half *, device const SegM *, device const NvGrp *, device const float *, constant SegP &, uint2, uint, uint, uint);

// Flat variant for the union down projection: a group's (segment, k-tile) items are spread over the simdgroups
// as one list (2 items in flight per lane), instead of k-splitting each short segment in turn (467 -> ? GB/s).
// Per tile: y_m += coef[seg][m] * (W_tile . x_m) for the rows m that selected the segment's expert.
template <int M>
kernel void nvfp4_segflat_m(device const uchar *W [[buffer(0)]], device const half *X [[buffer(1)]],
                            device float *Y [[buffer(2)]], device half *Yh [[buffer(3)]],
                            device const SegM *segs [[buffer(4)]], device const NvGrp *grps [[buffer(5)]],
                            device const float *coef [[buffer(6)]], constant SegP &p [[buffer(7)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8][M][16];
  NvGrp g = grps[tg.y];
  if (g.seg0 >= g.seg1) return;
  uint rb = tg.x, r = lane >> 1, hh = lane & 1, T = p.T;
  uint kt = segs[g.seg0].kt, n = (g.seg1 - g.seg0) * kt;
  float acc[M];
  for (int m = 0; m < M; m++) acc[m] = 0.0f;
  for (uint w = sg; w < n; w += 2 * nsg) {
    uint4 q[2]; uint sc[2]; uint si[2]; device const half4 *xb[2]; uint kk[2]; bool v1 = w + nsg < n;
    for (int j = 0; j < 2; j++) {
      uint wj = j == 0 ? w : (v1 ? w + nsg : w);
      si[j] = g.seg0 + wj / kt; kk[j] = wj % kt;
      SegM sd = segs[si[j]];
      device const uchar *t = W + sd.woff + ((ulong)rb * kt + kk[j]) * 576;
      q[j] = *(device const uint4 *)(t + r * 32 + hh * 16);
      sc[j] = *(device const ushort *)(t + 512 + r * 4 + hh * 2);
      xb[j] = (device const half4 *)(X + sd.xoff + hh * 32) + kk[j] * 16;
    }
    for (int j = 0; j < 2; j++) {
      if (j == 1 && !v1) break;
      float c0 = e4m3f(sc[j] & 255) * (1.0f / 256), c1 = e4m3f(sc[j] >> 8) * (1.0f / 256);
      uint xs4 = segs[si[j]].xs / 4;
      for (int m = 0; m < M; m++) {
        if ((uint)m >= T) break;
        float cf = coef[si[j] * M + m];
        if (cf == 0.0f) continue;
        device const half4 *x0 = xb[j] + m * xs4;
        float v = (dot8_fp4(q[j].x, x0[0], x0[1]) + dot8_fp4(q[j].y, x0[2], x0[3])) * c0;
        v += (dot8_fp4(q[j].z, x0[4], x0[5]) + dot8_fp4(q[j].w, x0[6], x0[7])) * c1;
        acc[m] = fma(v, cf, acc[m]);
      }
    }
  }
  for (int m = 0; m < M; m++) { float v = acc[m] + simd_shuffle_xor(acc[m], 1); if (hh == 0) red[sg][m][r] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint t = sg * 32 + lane;
  if (t < 16 * M && t / 16 < T) {
    uint m = t / 16, rr = t % 16;
    float v = 0.0f;
    for (uint i = 0; i < nsg; i++) v += red[i][m][rr];
    v *= FP4_FOLD;
    uint o = g.yoff + m * p.ys + rb * 16 + rr;
    if (g.flags & 4) v += Y[o];
    if (g.flags & 1) { v = max(v, 0.0f); v *= v; }
    if (g.flags & 2) Yh[o] = half(v); else Y[o] = v;
  }
}
template [[host_name("nvfp4_segflat_m2")]] kernel void nvfp4_segflat_m<2>(device const uchar *, device const half *, device float *, device half *, device const SegM *, device const NvGrp *, device const float *, constant SegP &, uint2, uint, uint, uint);
template [[host_name("nvfp4_segflat_m4")]] kernel void nvfp4_segflat_m<4>(device const uchar *, device const half *, device float *, device half *, device const SegM *, device const NvGrp *, device const float *, constant SegP &, uint2, uint, uint, uint);
template [[host_name("nvfp4_segflat_m8")]] kernel void nvfp4_segflat_m<8>(device const uchar *, device const half *, device float *, device half *, device const SegM *, device const NvGrp *, device const float *, constant SegP &, uint2, uint, uint, uint);
template [[host_name("nvfp4_segflat_m16")]] kernel void nvfp4_segflat_m<16>(device const uchar *, device const half *, device float *, device half *, device const SegM *, device const NvGrp *, device const float *, constant SegP &, uint2, uint, uint, uint);

// Union builder (one thread): unique experts over T rows' top-k. Up: group u = expert u, rows' x = latent
// [T][L]; out h[u][m][I] (relu2, half). Down: one group (index T*k) summing U segments, per-row coefficient
// = down global * routing weight if the row picked the expert, else 0. Slots >= U are empty groups.
// D2 exact mode (p.exact): also writes a per-row down table for nvfp4_gemv (dsegs/dgrps): group m = row m's k
// segments in its own slot order, x = the union's h[u][m] -> each row's fp32 down sum is bit-identical to T=1.
struct MoeU { uint k, I, L, T, M, P, dense, exact; ulong boff; };
kernel void moe_union(device const ulong2 *tab [[buffer(0)]], device const float2 *gs [[buffer(1)]],
                      device const uint *idx [[buffer(2)]], device const float *wt [[buffer(3)]],
                      device SegM *segs [[buffer(4)]], device NvGrp *grps [[buffer(5)]],
                      device float *coef [[buffer(6)]], constant MoeU &p [[buffer(7)]],
                      device NvSeg *dsegs [[buffer(8)]], device NvGrp *dgrps [[buffer(9)]],
                      uint i [[thread_position_in_threadgroup]]) {
  threadgroup uint ids[1024]; threadgroup uint first[1024]; threadgroup uint Us;
  uint N = p.T * p.k, M = p.M;
  if (i < N) ids[i] = idx[(i / p.k) * 64 + i % p.k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint f = 0;
  if (i < N) { f = 1; for (uint j = 0; j < i; j++) if (ids[j] == ids[i]) { f = 0; break; } }
  first[i] = f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i < N) {
    uint u = 0; for (uint j = 0; j < i; j++) u += first[j];
    if (i == N - 1) Us = u + f;
    if (f) {
      uint e = ids[i]; ulong2 tb = tab[e]; float2 g = gs[e];
      segs[u] = SegM{tb.x + p.boff, 0u, p.L / 64, p.L, 0u};
      grps[u] = NvGrp{u, u + 1, u * M * p.I, 3u};
      segs[N + u] = SegM{tb.y + p.boff, u * M * p.I, p.I / 64, p.I, 0u};
      for (uint m = 0; m < M; m++) {   // sparse union (phase 5): rows that did not select e get coefficient 0
        float c = 0.0f; bool sel = false;
        if (m < p.T) for (uint j = 0; j < p.k; j++) if (ids[m * p.k + j] == e) { c = g.y * wt[m * 64 + j]; sel = true; }
        coef[u * M + m] = sel || (p.dense & 1) ? g.x : 0.0f;
        coef[(N + u) * M + m] = c;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint U = Us;
  if (p.exact && i < N) {   // row m = i / k, slot j = i % k: union index of ids[i] = rank of its first occurrence
    uint fj = i; for (uint j = 0; j < i; j++) if (ids[j] == ids[i]) { fj = j; break; }
    uint u = 0; for (uint j = 0; j < fj; j++) u += first[j];
    uint m = i / p.k, j = i % p.k, e = ids[i];
    dsegs[i] = NvSeg{tab[e].y + p.boff, u * M * p.I + m * p.I, p.I / 64, gs[e].y * wt[m * 64 + j], 0u};
    if (j == 0) dgrps[m] = NvGrp{i, i + p.k, m * p.L, p.dense >> 8};
  }
  if (i < N && i >= U) grps[i] = NvGrp{0u, 0u, 0u, 0u};
  uint per = (U + p.P - 1) / p.P;   // down split into P partial groups -> partial outputs [P][T][L]
  if (i < p.P) {
    uint a = min(U, i * per), b = min(U, (i + 1) * per);
    grps[N + i] = NvGrp{N + a, N + b, i * p.T * p.L, 0u};
  }
}
// y[i] (+)= sum_q part[q][i]
kernel void sum_partials(device const float *part [[buffer(0)]], device float *y [[buffer(1)]],
                         constant uint4 &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {   // n, P, accum
  if (i >= p.x) return;
  float v = p.z ? y[i] : 0.0f;
  for (uint q = 0; q < p.y; q++) v += part[q * p.x + i];
  y[i] = v;
}

// Page touch (residency warm-up): read one word per 16 KiB page.
kernel void touch_pages(device const uint *W [[buffer(0)]], device atomic_uint *sink [[buffer(1)]],
                        constant ulong &npages [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= npages) return;
  uint v = W[(ulong)i * 4096];
  if (v == 0x9e3779b9u) atomic_fetch_add_explicit(sink, 1u, memory_order_relaxed);
}

// =============================================================================================
// Draft-head shortlist (MTP draft only): approximate logits from an NVFP4 copy of the fp8 lm_head
// (0.30 instead of 0.54 GB), keep the top DS_K of every 1024-entry vocab block, recompute those rows
// exactly from the fp8 head with the same per-lane arithmetic as the GEMV that would have produced them
// (mode 0 = fp8_gemv_m, mode 1 = fp8_gemv), then the argmax over the candidates (ties: lowest index).
// The draft equals the full head's argmax whenever the true top token is in its block's approx top DS_K.
// tg = (block, row), 1024 threads. part[row][block][DS_K] = (exact value, index).
#define DS_K 4
struct DsP { uint V, K, ldx, mode; float scale; };
kernel void draft_shortlist(device const float *approx [[buffer(0)]], device const uchar *W [[buffer(1)]],
                            device const half *X [[buffer(2)]], device float2 *part [[buffer(3)]],
                            constant DsP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32]; threadgroup uint bi[32]; threadgroup uint cand[DS_K];
  uint row = tg.y, n = tg.x * 1024 + tid;
  float key = n < p.V ? approx[(ulong)row * p.V + n] : -INFINITY;
  for (int j = 0; j < DS_K; j++) {
    float m = simd_max(key);
    uint c = simd_min(key == m ? n : 0xffffffffu);
    if (lane == 0) { bv[sg] = m; bi[sg] = c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float b = -INFINITY; uint ix = 0xffffffffu;
      for (uint i = 0; i < 32; i++) if (bv[i] > b || (bv[i] == b && bi[i] < ix)) { b = bv[i]; ix = bi[i]; }
      cand[j] = ix;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n == cand[j]) key = -INFINITY;
  }
  if (sg >= DS_K) return;
  uint c = cand[sg];
  float v = -INFINITY;
  if (c < p.V) {
    device const uchar *w0 = W + (ulong)c * p.K + lane * 16;
    device const half4 *xv = (device const half4 *)(X + (ulong)row * p.ldx + lane * 16);
    float acc = 0.0f;
    for (uint k = 0; k < p.K; k += 512) {
      uint4 q = *(device const uint4 *)(w0 + k);
      half4 h0 = xv[k / 4], h1 = xv[k / 4 + 1], h2 = xv[k / 4 + 2], h3 = xv[k / 4 + 3];
      if (p.mode == 1) {
        acc += dot4_fp8(q.x, h0) + dot4_fp8(q.y, h1) + dot4_fp8(q.z, h2) + dot4_fp8(q.w, h3);
      } else {
        float4 x0 = float4(h0), x1 = float4(h1), x2 = float4(h2), x3 = float4(h3);
        float2 s = fp8pair(q.x) * x0.xz; s = fma(fp8pair(q.x >> 8), x0.yw, s);
        s = fma(fp8pair(q.y), x1.xz, s); s = fma(fp8pair(q.y >> 8), x1.yw, s);
        s = fma(fp8pair(q.z), x2.xz, s); s = fma(fp8pair(q.z >> 8), x2.yw, s);
        s = fma(fp8pair(q.w), x3.xz, s); s = fma(fp8pair(q.w >> 8), x3.yw, s);
        acc += s.x + s.y;
      }
    }
    v = simd_sum(acc) * (p.scale * 256.0f);
  }
  if (lane == 0) part[((ulong)row * ((p.V + 1023) / 1024) + tg.x) * DS_K + sg] = float2(v, as_type<float>(c));
}
// argmax over a row's candidates (exact value, then lowest index). tg = row, 1024 threads.
kernel void draft_pick(device const float2 *part [[buffer(0)]], device uint *out [[buffer(1)]],
                       constant uint &n [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32]; threadgroup uint bi[32];
  float b = -INFINITY; uint ix = 0xffffffffu;
  for (uint i = tid; i < n; i += 1024) {
    float2 e = part[(ulong)row * n + i]; uint c = as_type<uint>(e.y);
    if (e.x > b || (e.x == b && c < ix)) { b = e.x; ix = c; }
  }
  float m = simd_max(b);
  uint c = simd_min(b == m ? ix : 0xffffffffu);
  if (lane == 0) { bv[sg] = m; bi[sg] = c; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float best = -INFINITY; uint r = 0xffffffffu;
    for (uint i = 0; i < 32; i++) if (bv[i] > best || (bv[i] == best && bi[i] < r)) { best = bv[i]; r = bi[i]; }
    out[row] = r;
  }
}
