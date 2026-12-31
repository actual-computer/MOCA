// nemotron-m5 Metal host shim (role G). See nm5_metal.h.
#import <Metal/Metal.h>
#include "nm5_metal.h"
#include <sys/mman.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct { uintptr_t base; size_t len; id<MTLBuffer> buf; } region;
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLCommandBuffer> cb;
static id<MTLComputeCommandEncoder> enc;
static region R[4096];
static int nR;
typedef struct { uintptr_t a, b; } rng;
static rng pr[1024], pw[1024], orr[16], ow[16]; static int npr, npw, nor, now_;
static double last_ms;
static int NV_SG = 8, pad3 = 1;
static id<MTLComputePipelineState> P_ssmc; static int ssmch;   // P
static id<MTLComputePipelineState> P_fp8m[17], P_bfm[17], P_nvm[17], P_rrows, P_grows, P_emb, P_amax, P_convr, P_ssmr, P_kvr;
static int argside; static id<MTLComputePipelineState> P_segf[17], P_segm[17], P_union, P_sump, P_touch; static float *moe_part; static int MOE_P = 4;   /* 16-32 is ~8% faster for T=3 routed but reorders the fp32 sum: spec diverges from greedy within 10-30 tokens */ static id<MTLComputePipelineState> P_bfx[17]; static id<MTLComputePipelineState> P_dsl, P_dpick;
static id<MTLComputePipelineState> P_nv, P_fp8, P_bf, P_rms, P_grms, P_conv, P_ssm, P_route, P_kv, P_attn, P_cvt, P_add, P_moeseg, P_amerge;
// per-command-buffer argument scratch for MoE segment tables (ring)
static uint8_t *argmem; static id<MTLBuffer> argbuf; static size_t argoff;
#define ARGSZ (32u << 20)

static id<MTLComputePipelineState> pso(id<MTLLibrary> lib, const char *name) {
  NSError *e = nil;
  id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!f) { fprintf(stderr, "metal: no function %s\n", name); return nil; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
  if (!p) fprintf(stderr, "metal: pso %s: %s\n", name, e.localizedDescription.UTF8String);
  return p;
}

static int mtl_inited;
int nm5_mtl_init(const char *path) {
  if (mtl_inited) return 0;
  dev = MTLCreateSystemDefaultDevice();
  if (!dev) return -1;
  q = [dev newCommandQueue];
  NSError *e = nil;
  id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]] error:&e];
  if (!lib) { fprintf(stderr, "metal: %s: %s\n", path, e.localizedDescription.UTF8String); return -1; }
  P_nv = pso(lib, "nvfp4_gemv"); P_fp8 = pso(lib, "fp8_gemv"); P_bf = pso(lib, "bf16_gemv");
  P_rms = pso(lib, "rmsnorm_h"); P_grms = pso(lib, "group_rmsnorm_h"); P_conv = pso(lib, "mamba_conv");
  P_ssm = pso(lib, "mamba_ssm"); P_route = pso(lib, "router_topk"); P_kv = pso(lib, "kv_append");
  P_attn = pso(lib, "attn_partial"); P_amerge = pso(lib, "attn_merge"); P_cvt = pso(lib, "f32_to_h"); P_add = pso(lib, "add_f32"); P_moeseg = pso(lib, "moe_segs");
  for (int m = 1; m <= 16; m *= 2) { char b[32];
    snprintf(b, 32, "fp8_gemv_m%d", m); P_fp8m[m] = pso(lib, b); snprintf(b, 32, "bf16_gemv_m%d", m); P_bfm[m] = pso(lib, b);
    snprintf(b, 32, "nvfp4_gemv_m%d", m); P_nvm[m] = pso(lib, b); }
  for (int m = 1; m <= 16; m *= 2) { char b[32]; snprintf(b, 32, "bf16_gemv_xf%d", m); P_bfx[m] = pso(lib, b); }
  for (int m = 2; m <= 16; m *= 2) { char b[32]; snprintf(b, 32, "nvfp4_seg_m%d", m); P_segm[m] = pso(lib, b); snprintf(b, 32, "nvfp4_segflat_m%d", m); P_segf[m] = pso(lib, b); }
  P_union = pso(lib, "moe_union"); P_sump = pso(lib, "sum_partials"); P_touch = pso(lib, "touch_pages");
  P_dsl = pso(lib, "draft_shortlist"); P_dpick = pso(lib, "draft_pick");
  if (getenv("NM5_MOE_P")) MOE_P = atoi(getenv("NM5_MOE_P"));
  moe_part = nm5_mtl_alloc((size_t)16 * 16 * 4096 * 4);
  P_rrows = pso(lib, "rmsnorm_rows"); P_grows = pso(lib, "group_rmsnorm_rows"); P_emb = pso(lib, "embed_gather");
  P_amax = pso(lib, "argmax_rows"); P_convr = pso(lib, "mamba_conv_rows"); P_ssmr = pso(lib, "mamba_ssm_rows");
  { const char *v = getenv("NM5_SSM_CH"); ssmch = v ? atoi(v) : 8; if (ssmch) { char b[32]; snprintf(b, 32, "mamba_ssm_rows_c%d", ssmch); P_ssmc = pso(lib, b); if (!P_ssmc) ssmch = 0; } }   // P: prefill scan, CH channels/simdgroup
  P_kvr = pso(lib, "kv_append_rows");
  if (getenv("NM5_NOPAD3")) pad3 = 0;
  if (getenv("NM5_NV_SG")) NV_SG = atoi(getenv("NM5_NV_SG"));
  argmem = nm5_mtl_alloc(ARGSZ);
  for (int i = 0; i < nR; i++) if ((uintptr_t)argmem == R[i].base) argbuf = R[i].buf;
  mtl_inited = P_nv && P_fp8 && P_bf && P_ssm && P_attn;
  return mtl_inited ? 0 : -1;
}

const char *nm5_mtl_device_name(void) {
  static char b[256]; snprintf(b, sizeof b, "%s (maxBufferLength %.1f GB)", dev.name.UTF8String, dev.maxBufferLength / 1e9); return b;
}

static int add_region(void *base, size_t len) {
  id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:base length:len options:MTLResourceStorageModeShared deallocator:nil];
  if (!b) { fprintf(stderr, "metal: wrap %zu B failed (max %llu)\n", len, (unsigned long long)dev.maxBufferLength); return -1; }
  R[nR++] = (region){(uintptr_t)base, len, b};
  return 0;
}

// Large maps: overlapping chunks of 2*S starting every S, so any tensor <= S lies inside one chunk.
int nm5_mtl_wrap(void *base, size_t len) {
  size_t pg = 16384;
  len = (len + pg - 1) / pg * pg;
  size_t mx = (size_t)dev.maxBufferLength / pg * pg;
  if (len <= mx) return add_region(base, len);
  size_t S = mx / 2 / pg * pg;
  for (size_t o = 0; o < len; o += S) {
    size_t l = len - o < 2 * S ? len - o : 2 * S;
    if (add_region((char *)base + o, l)) return -1;
    if (o + l >= len) break;
  }
  return 0;
}

void *nm5_mtl_alloc(size_t bytes) {
  bytes = (bytes + 16383) / 16384 * 16384;
  void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (p == MAP_FAILED || add_region(p, bytes)) return NULL;
  return p;
}

// [lo,hi) -> buffer/offset of a region that contains the whole span.
static id<MTLBuffer> res_span(uintptr_t lo, uintptr_t hi, NSUInteger *off) {
  for (int i = 0; i < nR; i++)
    if (lo >= R[i].base && hi <= R[i].base + R[i].len) { *off = lo - R[i].base; return R[i].buf; }
  fprintf(stderr, "metal: span %p+%zu not inside one wrapped region\n", (void *)lo, (size_t)(hi - lo)); abort();
}
static id<MTLBuffer> res(const void *p, NSUInteger *off) { return res_span((uintptr_t)p, (uintptr_t)p + 1, off); }
static void setb(const void *p, int i) { NSUInteger o; id<MTLBuffer> b = res(p, &o); [enc setBuffer:b offset:o atIndex:i]; }
static void setw(const void *p, size_t n, int i) { NSUInteger o; id<MTLBuffer> b = res_span((uintptr_t)p, (uintptr_t)p + n, &o); [enc setBuffer:b offset:o atIndex:i]; }

void nm5_mtl_begin(void) {
  @autoreleasepool {   // no pool above us: without this, dropped speculative steps stay allocated for the life of the process
    cb = [q commandBufferWithUnretainedReferences];
    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  }
  argside ^= 1; argoff = argside ? ARGSZ / 2 : 0; npr = npw = nor = now_ = 0;
}
static id<MTLCommandBuffer> inflight[8]; static int nin;
// D2: per-run counters: commits, CPU waits, and GPU idle gaps between consecutive command buffers
// (GPUStartTime(i) - GPUEndTime(i-1), only counted when positive: the submission/sync bubble).
static double cnt_commit, cnt_wait, gap_ms, gpu_busy_ms, prev_end;
void nm5_mtl_counters(double *c) { c[0] = cnt_commit; c[1] = cnt_wait; c[2] = gap_ms; c[3] = gpu_busy_ms; }
void nm5_mtl_counters_reset(void) { cnt_commit = cnt_wait = gap_ms = gpu_busy_ms = 0; prev_end = 0; }
void *nm5_mtl_commit(void) {
  cnt_commit++;
  [enc endEncoding];
  [cb commit];
  id<MTLCommandBuffer> c = cb; enc = nil; cb = nil;
  for (int i = 0; i < 8; i++) { int j = (nin + i) & 7; if (!inflight[j]) { inflight[j] = c; nin = j + 1; break; } }
  return (__bridge void *)c;
}
void nm5_mtl_wait(void *h) {
  id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)h;
  [c waitUntilCompleted];
  if (c.error) fprintf(stderr, "metal: %s\n", c.error.localizedDescription.UTF8String);
  last_ms = (c.GPUEndTime - c.GPUStartTime) * 1e3;
  cnt_wait++; gpu_busy_ms += last_ms;
  if (prev_end > 0 && c.GPUStartTime > prev_end) gap_ms += (c.GPUStartTime - prev_end) * 1e3;
  if (c.GPUEndTime > prev_end) prev_end = c.GPUEndTime;
  for (int i = 0; i < 8; i++) if (inflight[i] == c) inflight[i] = nil;
}
void nm5_mtl_end(void) { nm5_mtl_wait(nm5_mtl_commit()); }
// Encode now, commit later (speculative encoding while the GPU runs the previous step).
static id<MTLCommandBuffer> pending[4];
void *nm5_mtl_close(void) {
  [enc endEncoding];
  id<MTLCommandBuffer> c = cb; enc = nil; cb = nil;
  for (int i = 0; i < 4; i++) if (!pending[i]) { pending[i] = c; break; }
  return (__bridge void *)c;
}
static void unpend(id<MTLCommandBuffer> c) { for (int i = 0; i < 4; i++) if (pending[i] == c) pending[i] = nil; }
void nm5_mtl_submit(void *h) {
  id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)h;
  cnt_commit++;
  [c commit];
  for (int i = 0; i < 8; i++) { int j = (nin + i) & 7; if (!inflight[j]) { inflight[j] = c; nin = j + 1; break; } }
  unpend(c);
}
void nm5_mtl_drop(void *h) { unpend((__bridge id<MTLCommandBuffer>)h); }
double nm5_mtl_last_gpu_ms(void) { return last_ms; }

static void *argalloc(size_t n, NSUInteger *off) {
  argoff = (argoff + 63) & ~(size_t)63;
  if (argoff + n > (argside ? ARGSZ : ARGSZ / 2)) { fprintf(stderr, "metal: arg ring full\n"); abort(); }
  *off = argoff; argoff += n; return argmem + *off;
}

typedef struct { uint64_t woff; uint32_t xoff, kt; float c; uint32_t _p; } NvSeg;
typedef struct { uint32_t seg0, seg1, yoff, flags; } NvGrp;

// ---- hazard tracking: one concurrent encoder; a buffer-scope barrier is inserted only when an op
// reads what a pending (un-barriered) op wrote, or writes what a pending op read or wrote.
static int nbarriers, ndispatch;
static void rd(const void *p, size_t n) { orr[nor++] = (rng){(uintptr_t)p, (uintptr_t)p + n}; }
static void wr(const void *p, size_t n) { ow[now_++] = (rng){(uintptr_t)p, (uintptr_t)p + n}; }
static int ov(rng x, const rng *v, int n) { for (int i = 0; i < n; i++) if (x.a < v[i].b && v[i].a < x.b) return 1; return 0; }
static void op(void) {   // call after rd()/wr() of an op, before its dispatch
  int hz = 0;
  for (int i = 0; i < nor && !hz; i++) hz = ov(orr[i], pw, npw);
  for (int i = 0; i < now_ && !hz; i++) hz = ov(ow[i], pw, npw) || ov(ow[i], pr, npr);
  if (hz || npr + nor > 1024 || npw + now_ > 1024) { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; npr = npw = 0; nbarriers++; }
  for (int i = 0; i < nor; i++) pr[npr++] = orr[i];
  for (int i = 0; i < now_; i++) pw[npw++] = ow[i];
  nor = now_ = 0; ndispatch++;
}
void nm5_mtl_stats(int *dispatches, int *barriers) { *dispatches = ndispatch; *barriers = nbarriers; }

static void nv_run(id<MTLBuffer> wb, NSUInteger so, NSUInteger go, int nrb, int ngrp, const void *x, size_t xn,
                   void *y, size_t yn, int yread) {
  NSUInteger xo, yo;
  rd(argmem + so, go - so + 16 * ngrp + 16); rd(x, xn); wr(y, yn); if (yread) rd(y, yn); op();
  [enc setComputePipelineState:P_nv];
  [enc setBuffer:wb offset:0 atIndex:0];
  id<MTLBuffer> xb = res(x, &xo); [enc setBuffer:xb offset:xo atIndex:1];
  id<MTLBuffer> yb = res(y, &yo); [enc setBuffer:yb offset:yo atIndex:2]; [enc setBuffer:yb offset:yo atIndex:3];
  [enc setBuffer:argbuf offset:so atIndex:4];
  [enc setBuffer:argbuf offset:go atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake(nrb, ngrp, 1) threadsPerThreadgroup:MTLSizeMake(32 * NV_SG, 1, 1)];
}

// host-built segment tables; all segments must lie in one wrapped region
static void nv_dispatch(const void *const *W, int nseg_per_grp, int ngrp, const float *c, int N, int K,
                        const uint16_t *xh, int xstride, void *y, int ystride, int flags) {
  NSUInteger wo0, so, go;
  int nseg = nseg_per_grp * ngrp;
  uintptr_t lo = UINTPTR_MAX, hi = 0; size_t tb = (size_t)N * K / 2 * 9 / 8;
  for (int i = 0; i < nseg; i++) { uintptr_t a = (uintptr_t)W[i]; if (a < lo) lo = a; if (a + tb > hi) hi = a + tb; }
  id<MTLBuffer> wb = res_span(lo, hi, &wo0);
  NvSeg *S = argalloc(sizeof(NvSeg) * nseg, &so);
  NvGrp *G = argalloc(sizeof(NvGrp) * ngrp, &go);
  uintptr_t wbase = lo - wo0;
  for (int i = 0; i < nseg; i++)
    S[i] = (NvSeg){(uint64_t)((uintptr_t)W[i] - wbase), (uint32_t)((ngrp > 1 ? 0 : i) * xstride), (uint32_t)(K / 64), c[i], 0};
  for (int g = 0; g < ngrp; g++) G[g] = (NvGrp){(uint32_t)(g * nseg_per_grp), (uint32_t)((g + 1) * nseg_per_grp), (uint32_t)(g * ystride), (uint32_t)flags};
  size_t ysz = (size_t)ngrp * (ystride ? ystride : N) * ((flags & NM5_HALF_OUT) ? 2 : 4);
  nv_run(wb, so, go, N / 16, ngrp, xh, (size_t)(nseg_per_grp > 1 ? nseg * xstride : K) * 2, y, ysz, flags & NM5_ACCUM);
}

void nm5_mtl_nvfp4(const void *W, int N, int K, float scale, const uint16_t *xh, void *y, int flags) {
  nv_dispatch(&W, 1, 1, &scale, N, K, xh, 0, y, 0, flags);
}

void nm5_mtl_moe(const void *const *up, const void *const *dn, const float *c_up, const float *c_dn, int k,
                 int I, int L, const uint16_t *xh, uint16_t *hbuf, float *y, int flags) {
  nv_dispatch(up, 1, k, c_up, I, L, xh, 0, hbuf, I, NM5_RELU2 | NM5_HALF_OUT);
  nv_dispatch(dn, k, 1, c_dn, L, I, hbuf, I, y, 0, flags);
}

void nm5_mtl_moe_gpu(const void *wbase, size_t wspan, const uint64_t *tab, const float *gs, int E,
                     const uint32_t *idx, const float *wt, int k, int I, int L,
                     const uint16_t *xh, uint16_t *hbuf, float *y, int flags) {
  NSUInteger wo, so, go;
  id<MTLBuffer> wb = res_span((uintptr_t)wbase, (uintptr_t)wbase + wspan, &wo);
  NvSeg *S = argalloc(sizeof(NvSeg) * 2 * k, &so); (void)S;
  argalloc(sizeof(NvGrp) * (k + 1), &go);
  rd(tab, (size_t)E * 16); rd(gs, (size_t)E * 8); rd(idx, k * 4); rd(wt, k * 4); wr(argmem + so, go - so + 16 * (k + 1)); op();
  [enc setComputePipelineState:P_moeseg];
  setb(tab, 0); setb(gs, 1); setb(idx, 2); setb(wt, 3);
  [enc setBuffer:argbuf offset:so atIndex:4]; [enc setBuffer:argbuf offset:go atIndex:5];
  struct { uint32_t k, I, L, f; uint64_t boff; } p = {(uint32_t)k, (uint32_t)I, (uint32_t)L, (uint32_t)flags, (uint64_t)wo};
  [enc setBytes:&p length:sizeof p atIndex:6];
  [enc dispatchThreads:MTLSizeMake(k, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  nv_run(wb, so, go, I / 16, k, xh, (size_t)L * 2, hbuf, (size_t)k * I * 2, 0);
  nv_run(wb, so, go + 16 * k, L / 16, 1, hbuf, (size_t)k * I * 2, y, (size_t)L * 4, flags & NM5_ACCUM);
}

// fp8/bf16 row GEMVs: one simdgroup per 2 rows, so the threadgroup size only changes how many threadgroups a
// small-N GEMV spreads over (more for the latent/router/shared projections). NM5_SMALLTG / NM5_SMALLN.
static int row_tg(int N) {
  static int tg = -1, sn; if (tg < 0) { tg = getenv("NM5_SMALLTG") ? atoi(getenv("NM5_SMALLTG")) : 256; sn = getenv("NM5_SMALLN") ? atoi(getenv("NM5_SMALLN")) : 4096; }
  return N <= sn ? tg : 256;
}
static void rowgemv(id<MTLComputePipelineState> P, const void *W, int N, int K, float scale, const uint16_t *xh, void *y, int flags) {
  rd(xh, (size_t)K * 2); wr(y, (size_t)N * ((flags & NM5_HALF_OUT) ? 2 : 4)); if (flags & NM5_ACCUM) rd(y, (size_t)N * 4); op();
  [enc setComputePipelineState:P];
  setw(W, (size_t)N * K * (P == P_bf ? 2 : 1), 0); setb(xh, 1); setb(y, 2); setb(y, 3);
  uint32_t p[4] = {(uint32_t)N, (uint32_t)K, (uint32_t)flags, 0}; memcpy(&p[3], &scale, 4);
  [enc setBytes:p length:16 atIndex:4];
  int th = row_tg(N), rows_per_tg = th / 32 * 2;   // simdgroups x 2 rows (per-row arithmetic independent of th)
  [enc dispatchThreadgroups:MTLSizeMake((N + rows_per_tg - 1) / rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
}
void nm5_mtl_fp8(const void *W, int N, int K, float scale, const uint16_t *xh, void *y, int flags) { rowgemv(P_fp8, W, N, K, scale, xh, y, flags); }
void nm5_mtl_bf16(const void *W, int N, int K, float scale, const uint16_t *xh, void *y, int flags) { rowgemv(P_bf, W, N, K, scale, xh, y, flags); }

void nm5_mtl_rmsnorm_h(const float *x, const float *w, uint16_t *out, int n, float eps) {
  rd(x, n * 4); rd(w, n * 4); wr(out, n * 2); op();
  [enc setComputePipelineState:P_rms]; setb(x, 0); setb(w, 1); setb(out, 2);
  uint32_t p[2] = {(uint32_t)n, 0}; memcpy(&p[1], &eps, 4); [enc setBytes:p length:8 atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}
void nm5_mtl_group_rmsnorm_h(const float *y, const float *w, uint16_t *out, int n, int gs, float eps) {
  rd(y, n * 4); rd(w, n * 4); wr(out, n * 2); op();
  [enc setComputePipelineState:P_grms]; setb(y, 0); setb(w, 1); setb(out, 2);
  uint32_t p[2] = {(uint32_t)gs, 0}; memcpy(&p[1], &eps, 4); [enc setBytes:p length:8 atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(n / gs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void nm5_mtl_mamba_conv(const float *zx, float *cst, const float *cw, const float *cb_, float *xbc,
                        const float *dtb, float *dts, int MI, int CD, int NH) {
  rd(zx, (size_t)(MI + CD + NH) * 4); rd(cst, CD * 12); wr(cst, CD * 12); wr(xbc, CD * 4); wr(dts, NH * 4); op();
  [enc setComputePipelineState:P_conv];
  setb(zx, 0); setb(cst, 1); setb(cw, 2); setb(cb_, 3); setb(xbc, 4); setb(dtb, 5); setb(dts, 6);
  uint32_t p[4] = {(uint32_t)MI, (uint32_t)CD, (uint32_t)NH, 0}; [enc setBytes:p length:16 atIndex:7];
  [enc dispatchThreads:MTLSizeMake(CD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void nm5_mtl_mamba_ssm(float *S, const float *xbc, const float *dts, const float *A, const float *D,
                       const float *z, float *y, int NH, int HD, int NS, int G) {
  size_t ss = (size_t)NH * HD * NS * 4; rd(S, ss); wr(S, ss); rd(xbc, (size_t)(NH * HD + 2 * G * NS) * 4); rd(dts, NH * 4); rd(z, (size_t)NH * HD * 4); wr(y, (size_t)NH * HD * 4); op();
  [enc setComputePipelineState:P_ssm];
  setb(S, 0); setb(xbc, 1); setb(dts, 2); setb(A, 3); setb(D, 4); setb(z, 5); setb(y, 6);
  uint32_t p[4] = {(uint32_t)NH, (uint32_t)HD, (uint32_t)NS, (uint32_t)G}; [enc setBytes:p length:16 atIndex:7];
  [enc dispatchThreadgroups:MTLSizeMake(NH * HD / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void nm5_mtl_router(const float *logit, const float *bias, uint32_t *idx, float *wt, int E, int k, float scale, int norm) {
  rd(logit, E * 4); wr(idx, k * 4); wr(wt, k * 4); op();
  [enc setComputePipelineState:P_route]; setb(logit, 0); setb(bias, 1); setb(idx, 2); setb(wt, 3);
  uint32_t p[4] = {(uint32_t)E, (uint32_t)k, 0, (uint32_t)norm}; memcpy(&p[2], &scale, 4); [enc setBytes:p length:16 atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake((E + 31) / 32 * 32, 1, 1)];
}
void nm5_mtl_kv_append(const float *k, const float *v, uint16_t *Kc, uint16_t *Vc, int nkv, int t, int ctx) {
  rd(k, nkv * 512); rd(v, nkv * 512); wr(Kc, (size_t)nkv * ctx * 256); wr(Vc, (size_t)nkv * ctx * 256); op();
  [enc setComputePipelineState:P_kv]; setb(k, 0); setb(v, 1); setb(Kc, 2); setb(Vc, 3);
  uint32_t p[2] = {(uint32_t)t, (uint32_t)ctx}; [enc setBytes:p length:8 atIndex:4];
  [enc dispatchThreads:MTLSizeMake(nkv * 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static float *attn_part; static size_t attn_part_n;
void nm5_mtl_attn(const float *qv, const uint16_t *Kc, const uint16_t *Vc, uint16_t *out, int nq, int nkv, int T, int ctx) {
  uint32_t CH = getenv("NM5_ACH") ? atoi(getenv("NM5_ACH")) : 64, mc = (ctx + CH - 1) / CH, nch = (T + CH - 1) / CH;
  size_t need = (size_t)nq * mc * 132 * 4;
  if (need > attn_part_n) { attn_part = nm5_mtl_alloc(need); attn_part_n = need; }   // grows outside a token only
  uint32_t p[4] = {(uint32_t)nq, (uint32_t)nkv, (uint32_t)T, (uint32_t)ctx};
  rd(qv, nq * 512); rd(Kc, (size_t)nkv * ctx * 256); rd(Vc, (size_t)nkv * ctx * 256); wr(attn_part, need); op();
  [enc setComputePipelineState:P_attn]; setb(qv, 0); setb(Kc, 1); setb(Vc, 2); setb(attn_part, 3);
  [enc setBytes:p length:16 atIndex:4]; [enc setBytes:&CH length:4 atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake(nkv, nch, 1) threadsPerThreadgroup:MTLSizeMake(32 * (nq / nkv / 4), 1, 1)];
  if (getenv("NM5_NOMERGE")) return;
  rd(attn_part, need); wr(out, nq * 256); op();
  [enc setComputePipelineState:P_amerge]; setb(attn_part, 0); setb(out, 1);
  [enc setBytes:p length:16 atIndex:2]; [enc setBytes:&CH length:4 atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
void nm5_mtl_f32_to_h(const float *x, uint16_t *y, int n) {
  rd(x, n * 4); wr(y, n * 2); op();
  [enc setComputePipelineState:P_cvt]; setb(x, 0); setb(y, 1);
  [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void nm5_mtl_add(float *x, const float *y, int n) {
  rd(x, n * 4); rd(y, n * 4); wr(x, n * 4); op();
  [enc setComputePipelineState:P_add]; setb(x, 0); setb(y, 1);
  [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ============================ phase 3: multi-row ops ============================
typedef struct { uint32_t N, K, flags; float scale; uint32_t ldx, ldy, a, b; } RowP;
static void gemv_m(id<MTLComputePipelineState> P, int fmt, const void *W, int N, int K, float scale, int M,
                   const void *xh, int ldx, void *y, int ldy, int flags) {
  int ob = (flags & NM5_HALF_OUT) ? 2 : 4;
  size_t wbytes = fmt == 1 ? (size_t)N * K / 2 * 9 / 8 : (size_t)N * K * (fmt >= 3 ? 2 : 1);
  rd(xh, ((size_t)(M - 1) * ldx + K) * (fmt == 4 ? 4 : 2)); wr(y, ((size_t)(M - 1) * ldy + N) * ob);
  if (flags & NM5_ACCUM) rd(y, ((size_t)(M - 1) * ldy + N) * 4);
  op();
  [enc setComputePipelineState:P];
  setw(W, wbytes, 0); setb(xh, 1); setb(y, 2); setb(y, 3);
  RowP p = {(uint32_t)N, (uint32_t)K, (uint32_t)flags, scale, (uint32_t)ldx, (uint32_t)ldy, 0, 0};
  [enc setBytes:&p length:sizeof p atIndex:4];
  if (fmt == 1) [enc dispatchThreadgroups:MTLSizeMake(N / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  else { int th = row_tg(N), rpt = th / 32 * 2; [enc dispatchThreadgroups:MTLSizeMake((N + rpt - 1) / rpt, 1, 1) threadsPerThreadgroup:MTLSizeMake(th, 1, 1)]; }
}
int nm5_mtl_gemm_rows(int fmt, const void *W, int N, int K, float scale, int M, const void *A, int ldx, void *y, int ldy, int flags);
void nm5_mtl_gemv(int fmt, const void *W, int N, int K, float scale, int M, const uint16_t *xh, int ldx,
                  void *y, int ldy, int flags) {
  if (nm5_mtl_gemm_rows(fmt, W, N, K, scale, M, xh, ldx, y, ldy, flags)) return;
  int ob = (flags & NM5_HALF_OUT) ? 2 : 4;
  while (M > 0) {
    static int m1m = -1; if (m1m < 0) m1m = getenv("NM5_M1M") ? atoi(getenv("NM5_M1M")) : 1;   // D2: T=1 through the M-row kernels (same per-row arithmetic as verify rows: spec == greedy bit for bit; same speed). 0 = old tuned M=1 kernels
    if (M == 1 && m1m && fmt <= 3) { gemv_m(fmt == 1 ? P_nvm[1] : fmt == 2 ? P_fp8m[1] : P_bfm[1], fmt, W, N, K, scale, 1, xh, ldx, y, ldy, flags); return; }
    if (M == 1) {
      if (fmt == 1) nm5_mtl_nvfp4(W, N, K, scale, xh, y, flags);
      else if (!(flags & NM5_RELU2)) rowgemv(fmt == 2 ? P_fp8 : P_bf, W, N, K, scale, xh, y, flags);
      else gemv_m(fmt == 2 ? P_fp8m[2] : P_bfm[2], fmt, W, N, K, scale, 1, xh, ldx, y, ldy, flags);   // unreachable in practice
      return;
    }
    int m = M >= 16 ? 16 : M >= 8 ? 8 : M >= 4 ? 4 : M == 3 && pad3 ? 4 : 2;
    if (m > M) {   // M=3 run as the M=4 kernel: rows >= M are computed from stale inputs and never read
      gemv_m(fmt == 1 ? P_nvm[m] : fmt == 2 ? P_fp8m[m] : P_bfm[m], fmt, W, N, K, scale, m, xh, ldx, y, ldy, flags); return; }
    gemv_m(fmt == 1 ? P_nvm[m] : fmt == 2 ? P_fp8m[m] : P_bfm[m], fmt, W, N, K, scale, m, xh, ldx, y, ldy, flags);
    M -= m; xh += (size_t)m * ldx; y = (char *)y + (size_t)m * ldy * ob;
  }
}
void nm5_mtl_rmsnorm_rows(const float *x, int ldx, const float *w, void *out, int ldo, int n, int rows, float eps, int f32out) {
  rd(x, ((size_t)(rows - 1) * ldx + n) * 4); rd(w, n * 4); wr(out, ((size_t)(rows - 1) * ldo + n) * (f32out ? 4 : 2)); op();
  [enc setComputePipelineState:P_rrows]; setb(x, 0); setb(w, 1); setb(out, 2); setb(out, 3);
  uint32_t p[4] = {(uint32_t)n, 0, (uint32_t)ldx, (uint32_t)ldo}; memcpy(&p[1], &eps, 4); [enc setBytes:p length:16 atIndex:4];
  uint32_t f = f32out; [enc setBytes:&f length:4 atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}
void nm5_mtl_group_rmsnorm_rows(const float *y, const float *w, uint16_t *out, int n, int gs, int rows, float eps) {
  rd(y, (size_t)rows * n * 4); rd(w, n * 4); wr(out, (size_t)rows * n * 2); op();
  [enc setComputePipelineState:P_grows]; setb(y, 0); setb(w, 1); setb(out, 2);
  uint32_t p[4] = {(uint32_t)gs, 0, (uint32_t)n, 0}; memcpy(&p[1], &eps, 4); [enc setBytes:p length:16 atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(n / gs, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void nm5_mtl_embed(const void *E, size_t ebytes, const uint32_t *tok, float *x, int H, int rows) {
  rd(tok, rows * 4); wr(x, (size_t)rows * H * 4); op();
  [enc setComputePipelineState:P_emb]; setw(E, ebytes, 0); setb(tok, 1); setb(x, 2);
  uint32_t h = H; [enc setBytes:&h length:4 atIndex:3];
  [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void nm5_mtl_argmax(const float *lg, uint32_t *out, int V, int rows) {
  rd(lg, (size_t)rows * V * 4); wr(out, rows * 4); op();
  [enc setComputePipelineState:P_amax]; setb(lg, 0); setb(out, 1);
  uint32_t v = V; [enc setBytes:&v length:4 atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}
void nm5_mtl_mamba_conv_rows(const float *zx, int IP, const float *cin, float *cout, float *cck, int ck,
                             float *cck2, int ck2, const float *cw, const float *cb_, float *xbc, const float *dtb, float *dts,
                             int MI, int CD, int NH, int T) {
  rd(zx, (size_t)T * IP * 4); rd(cin, CD * 12); wr(cout, CD * 12); if (ck >= 0) wr(cck, CD * 12); if (ck2 >= 0) wr(cck2, CD * 12);
  wr(xbc, (size_t)T * CD * 4); wr(dts, (size_t)T * NH * 4); op();
  [enc setComputePipelineState:P_convr];
  setb(zx, 0); setb(cin, 1); setb(cout, 2); setb(cck ? cck : cout, 3); setb(cw, 4); setb(cb_, 5); setb(xbc, 6); setb(dtb, 7); setb(dts, 8);
  uint32_t p[8] = {(uint32_t)MI, (uint32_t)CD, (uint32_t)NH, (uint32_t)T, (uint32_t)IP, (uint32_t)ck, (uint32_t)ck2, 0};
  [enc setBytes:p length:32 atIndex:9]; setb(cck2 ? cck2 : cout, 10);
  [enc dispatchThreads:MTLSizeMake(CD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void nm5_mtl_mamba_ssm_rows(const float *Sin, float *Sout, float *Sck, int ck, float *Sck2, int ck2, const float *xbc, const float *dts,
                            const float *A, const float *D, const float *zx, int IP, float *y,
                            int NH, int HD, int G, int CD, int T) {
  static int skip = -1; if (skip < 0) skip = getenv("NM5_SKIP_SSM") != NULL; if (skip && T > 8) return;   // timing-only probe (wrong output)
  size_t ss = (size_t)NH * HD * 128 * 4;
  rd(Sin, ss); wr(Sout, ss); if (ck >= 0) wr(Sck, ss); if (ck2 >= 0) wr(Sck2, ss); rd(xbc, (size_t)T * CD * 4); rd(dts, (size_t)T * NH * 4);
  rd(zx, (size_t)T * IP * 4); wr(y, (size_t)T * NH * HD * 4); op();
  int useC = ssmch && T > 8 && HD % ssmch == 0;
  [enc setComputePipelineState:useC ? P_ssmc : P_ssmr];
  setb(Sin, 0); setb(Sout, 1); setb(Sck ? Sck : Sout, 2); setb(xbc, 3); setb(dts, 4); setb(A, 5); setb(D, 6); setb(zx, 7); setb(y, 8);
  uint32_t p[8] = {(uint32_t)NH, (uint32_t)HD, (uint32_t)G, (uint32_t)T, (uint32_t)IP, (uint32_t)CD, (uint32_t)ck, (uint32_t)ck2};
  [enc setBytes:p length:32 atIndex:9]; setb(Sck2 ? Sck2 : Sout, 10);
  [enc dispatchThreadgroups:MTLSizeMake((NH * HD / (useC ? ssmch : 1) + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void nm5_mtl_kv_append_rows(const float *k, const float *v, uint16_t *Kc, uint16_t *Vc, int nkv, int t0, int rows, int ctx) {
  rd(k, (size_t)rows * nkv * 512); rd(v, (size_t)rows * nkv * 512); wr(Kc, (size_t)nkv * ctx * 256); wr(Vc, (size_t)nkv * ctx * 256); op();
  [enc setComputePipelineState:P_kvr]; setb(k, 0); setb(v, 1); setb(Kc, 2); setb(Vc, 3);
  uint32_t p[4] = {(uint32_t)t0, (uint32_t)ctx, (uint32_t)nkv, 0}; [enc setBytes:p length:16 atIndex:4];
  [enc dispatchThreads:MTLSizeMake((size_t)rows * nkv * 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
// attention for rows r: query row r sees T0 + r keys. part: caller scratch, >= rows * nq * ceil(ctx/CH) * 132 floats.
void nm5_mtl_attn_rows(const float *qv, const uint16_t *Kc, const uint16_t *Vc, uint16_t *out, int nq, int nkv,
                       int T0, int rows, int ctx, float *part) {
  uint32_t CH = 64, mc = (ctx + CH - 1) / CH; size_t per = (size_t)nq * mc * 132;
  for (int r = 0; r < rows; r++) {
    const float *q = qv + (size_t)r * nq * 128; float *pp = part + per * r; uint16_t *o = out + (size_t)r * nq * 128;
    uint32_t T = T0 + r, nch = (T + CH - 1) / CH;
    uint32_t p[4] = {(uint32_t)nq, (uint32_t)nkv, T, (uint32_t)ctx};
    rd(q, nq * 512); rd(Kc, (size_t)nkv * ctx * 256); rd(Vc, (size_t)nkv * ctx * 256); wr(pp, per * 4); op();
    [enc setComputePipelineState:P_attn]; setb(q, 0); setb(Kc, 1); setb(Vc, 2); setb(pp, 3);
    [enc setBytes:p length:16 atIndex:4]; [enc setBytes:&CH length:4 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(nkv, nch, 1) threadsPerThreadgroup:MTLSizeMake(32 * (nq / nkv / 4), 1, 1)];
  }
  for (int r = 0; r < rows; r++) {
    float *pp = part + per * r; uint16_t *o = out + (size_t)r * nq * 128;
    uint32_t p[4] = {(uint32_t)nq, (uint32_t)nkv, (uint32_t)(T0 + r), (uint32_t)ctx};
    rd(pp, per * 4); wr(o, nq * 256); op();
    [enc setComputePipelineState:P_amerge]; setb(pp, 0); setb(o, 1);
    [enc setBytes:p length:16 atIndex:2]; [enc setBytes:&CH length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }
}

// bf16 weights, fp32 activations x [M][ldx], fp32 out
void nm5_mtl_bf16_xf(const void *W, int N, int K, float scale, int M, const float *x, int ldx, float *y, int ldy, int flags) {
  if (nm5_mtl_gemm_rows(4, W, N, K, scale, M, x, ldx, y, ldy, flags)) return;
  while (M > 0) {
    int m = M >= 16 ? 16 : M >= 8 ? 8 : M >= 4 ? 4 : M == 3 && pad3 ? 4 : M >= 2 ? 2 : 1;
    if (m > M) { gemv_m(P_bfx[m], 4, W, N, K, scale, m, x, ldx, y, ldy, flags & NM5_ACCUM); return; }
    gemv_m(P_bfx[m], 4, W, N, K, scale, m, x, ldx, y, ldy, flags & NM5_ACCUM);
    M -= m; x += (size_t)m * ldx; y += (size_t)m * ldy;
  }
}

// Routed MoE over T (2..8) rows; each selected expert's weights read once for all rows.
// idx/wt: [T][64]; xh latent half [T][L]; hbuf half >= T*k*M*I; y f32 [T][L].
void nm5_mtl_moe_rows(const void *wbase, size_t wspan, const uint64_t *tab, const float *gs, int E,
                      const uint32_t *idx, const float *wt, int k, int I, int L, int T,
                      const uint16_t *xh, uint16_t *hbuf, float *y, int flags) {
  int M = T <= 2 ? 2 : T <= 4 ? 4 : T <= 8 ? 8 : 16, N = T * k;
  NSUInteger wo, so, go, co;
  id<MTLBuffer> wb = res_span((uintptr_t)wbase, (uintptr_t)wbase + wspan, &wo);
  static int exact = -1; if (exact < 0) exact = getenv("NM5_MOE_EXACT") ? atoi(getenv("NM5_MOE_EXACT")) : 1;   // D2
  NSUInteger dso, dgo;
  argalloc(24 * 2 * N, &so); argalloc(16 * (N + MOE_P), &go); argalloc(4 * 2 * N * M, &co);
  argalloc(24 * N, &dso); argalloc(16 * T, &dgo);
  rd(tab, (size_t)E * 16); rd(gs, (size_t)E * 8); rd(idx, T * 256); rd(wt, T * 256); wr(argmem + so, dgo + 16 * T - so); op();
  [enc setComputePipelineState:P_union];
  setb(tab, 0); setb(gs, 1); setb(idx, 2); setb(wt, 3);
  [enc setBuffer:argbuf offset:so atIndex:4]; [enc setBuffer:argbuf offset:go atIndex:5]; [enc setBuffer:argbuf offset:co atIndex:6];
  static int dense = -1; if (dense < 0) dense = getenv("NM5_UNION_DENSE") != NULL;   // phase 5: sparse union by default
  struct { uint32_t k, I, L, T, M, P, dense, exact; uint64_t boff; } p = {(uint32_t)k, (uint32_t)I, (uint32_t)L, (uint32_t)T, (uint32_t)M, (uint32_t)MOE_P,
    (uint32_t)dense | ((flags & NM5_ACCUM) ? 4u << 8 : 0u), (uint32_t)exact, (uint64_t)wo};
  [enc setBytes:&p length:sizeof p atIndex:7];
  [enc setBuffer:argbuf offset:dso atIndex:8]; [enc setBuffer:argbuf offset:dgo atIndex:9];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake((N + 31) / 32 * 32 > 32 ? (N + 31) / 32 * 32 : 32, 1, 1)];
  NSUInteger xo, ho, yo;
  // up: N groups (U used), relu2 -> half h[u][m][I]
  size_t hsz = (size_t)N * M * I * 2;
  rd(argmem + so, co - so + 8 * N * M); rd(xh, (size_t)T * L * 2); wr(hbuf, hsz); op();
  [enc setComputePipelineState:P_segm[M]];
  [enc setBuffer:wb offset:0 atIndex:0];
  id<MTLBuffer> xb = res(xh, &xo); [enc setBuffer:xb offset:xo atIndex:1];
  id<MTLBuffer> hb = res(hbuf, &ho); [enc setBuffer:hb offset:ho atIndex:2]; [enc setBuffer:hb offset:ho atIndex:3];
  [enc setBuffer:argbuf offset:so atIndex:4]; [enc setBuffer:argbuf offset:go atIndex:5]; [enc setBuffer:argbuf offset:co atIndex:6];
  uint32_t sp[4] = {(uint32_t)T, (uint32_t)I, 0, 0}; [enc setBytes:sp length:16 atIndex:7];
  static int skipu = -1, skipd = -1; if (skipu < 0) { skipu = getenv("NM5_U_SKIPUP") != NULL; skipd = getenv("NM5_U_SKIPDOWN") != NULL; }
  if (!skipu) [enc dispatchThreadgroups:MTLSizeMake(I / 16, N, 1) threadsPerThreadgroup:MTLSizeMake(32 * NV_SG, 1, 1)];
  if (skipd) return;
  if (exact) {   // per-row down in T=1 slot order (bit-identical to greedy); duplicates re-read (mostly cache hits)
    nv_run(wb, dso, dgo, L / 16, T, hbuf, hsz, y, (size_t)T * L * 4, flags & NM5_ACCUM);
    return;
  }
  // down: groups N..N+P-1 each sum a range of the U segments into a partial output; then reduce
  size_t psz = (size_t)MOE_P * T * L * 4;
  rd(hbuf, hsz); wr(moe_part, psz); op();
  static int flat = -1; if (flat < 0) flat = getenv("NM5_UNION_FLAT") != NULL;   // measured no faster, rounds differently
  if (flat) [enc setComputePipelineState:P_segf[M]];
  [enc setBuffer:hb offset:ho atIndex:1];
  NSUInteger po; id<MTLBuffer> pb = res(moe_part, &po); [enc setBuffer:pb offset:po atIndex:2]; [enc setBuffer:pb offset:po atIndex:3];
  [enc setBuffer:argbuf offset:go + 16 * N atIndex:5];
  uint32_t sp2[4] = {(uint32_t)T, (uint32_t)L, 0, 0}; [enc setBytes:sp2 length:16 atIndex:7];
  [enc dispatchThreadgroups:MTLSizeMake(L / 16, MOE_P, 1) threadsPerThreadgroup:MTLSizeMake(32 * NV_SG, 1, 1)];
  rd(moe_part, psz); wr(y, (size_t)T * L * 4); if (flags & NM5_ACCUM) rd(y, (size_t)T * L * 4); op();
  [enc setComputePipelineState:P_sump]; setb(moe_part, 0);
  id<MTLBuffer> yb = res(y, &yo); [enc setBuffer:yb offset:yo atIndex:1];
  uint32_t rp[4] = {(uint32_t)(T * L), (uint32_t)MOE_P, (uint32_t)((flags & NM5_ACCUM) != 0), 0}; [enc setBytes:rp length:16 atIndex:2];
  [enc dispatchThreads:MTLSizeMake(T * L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void nm5_mtl_touch(const void *base, size_t len) {   // whole range must be inside one wrapped region
  static uint32_t *sink; if (!sink) sink = nm5_mtl_alloc(16384);
  uint64_t np = len / 16384;
  op();
  [enc setComputePipelineState:P_touch]; setw(base, np * 16384, 0); setb(sink, 1);
  [enc setBytes:&np length:8 atIndex:2];
  [enc dispatchThreads:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ---- exported for nm5_vis.m (vision tower): pointer -> (MTLBuffer, offset), device ----
void *nm5_mtl_resolve(const void *p, size_t n, size_t *off) {
  NSUInteger o; id<MTLBuffer> b = res_span((uintptr_t)p, (uintptr_t)p + (n ? n : 1), &o); *off = o; return (__bridge void *)b;
}
void *nm5_mtl_device(void) { return (__bridge void *)dev; }
int nm5_mtl_ready(void) { return dev != nil; }

// =============================================================================================
// Phase 5 (G): prefill on the GPU matrix units. tops.metal (Metal 4.1, MetalPerformancePrimitives) is
// compiled at runtime (the installed SDK's offline compiler predates Metal 4). M >= gemm_min rows use the
// tensor-op GEMMs; the routed MoE of a prefill chunk runs grouped by expert (each expert read once per chunk).
// =============================================================================================
#include "build/tops_src.h"
static id<MTLComputePipelineState> T_fp8, T_bf, T_bfx, T_nv, T_router, T_bucket, T_gather, T_grouped, T_combine, T_qprep, T_pfattn, T_kprep, T_wlist, T_gw, T_gw32; static int BM32T = 1536, GWBM = 64, PFQ = 16, PFS = 4, PFF = 0, PFK = 0;
static int tops_state, gemm_min = 32;
static int tops(void) {
  if (tops_state) return tops_state > 0;
  tops_state = -1;
  if (getenv("NM5_NOTOPS")) return 0;
  NSString *src = [[NSString alloc] initWithBytes:tops_metal length:tops_metal_len encoding:NSUTF8StringEncoding];
  MTLCompileOptions *o = [MTLCompileOptions new]; o.languageVersion = (MTLLanguageVersion)0x40001;   // Metal 4.1
  NSError *e = nil; id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&e];
  if (!lib) { fprintf(stderr, "metal: tops compile: %s\n", e.localizedDescription.UTF8String); return 0; }
  T_fp8 = pso(lib, "tgemm_fp8"); T_bf = pso(lib, "tgemm_bf16"); T_bfx = pso(lib, "tgemm_bf16x"); T_nv = pso(lib, "tgemm_nv");
  T_router = pso(lib, "router_rows"); T_bucket = pso(lib, "moe_bucket"); T_gather = pso(lib, "moe_gather");
  T_grouped = pso(lib, "moe_grouped"); T_combine = pso(lib, "moe_combine");
  { const char *v = getenv("NM5_MOE_WL"); if (!v || strcmp(v, "0")) { GWBM = v ? atoi(v) : 0; T_wlist = pso(lib, "moe_worklist");   // P: 0 = 32-row blocks up to NM5_MOE_BM32T rows (sparser experts), else 64
      T_gw = pso(lib, "moe_grouped_w64"); T_gw32 = pso(lib, "moe_grouped_w32"); if (getenv("NM5_MOE_BM32T")) BM32T = atoi(getenv("NM5_MOE_BM32T")); } }
  { const char *v = getenv("NM5_PF_ATTN"); if (!v) v = "1"; if (strcmp(v, "0")) { /* default on (P): fp32 Q.K/P variant matches per-row attention to 1 half ulp; gate passes. 0 = per-row */ char b[64]; snprintf(b, 64, "pf_attn%s", strcmp(v, "1") ? v : "kfp_16_64_4");   // prefix: f = fp32 Q, p = fp32 P (else half); measured lowest KL vs per-row attention
      int k2 = 0; PFK = b[7] == 'k'; PFF = b[7] == 'f' || PFK; sscanf(strchr(b + 7, '_') + 1, "%d_%d_%d", &PFQ, &k2, &PFS);
      if (PFK) T_kprep = pso(lib, "pf_kprep"); T_qprep = pso(lib, "pf_qprep"); T_pfattn = pso(lib, b); } }
  if (getenv("NM5_GEMM_MIN")) gemm_min = atoi(getenv("NM5_GEMM_MIN"));
  if (T_fp8 && T_bf && T_bfx && T_nv && T_router && T_bucket && T_gather && T_grouped && T_combine) tops_state = 1;
  return tops_state > 0;
}
int nm5_mtl_tops_ok(void) { return tops(); }

typedef struct { int M, N, K, lda, ldy, flags; float scale; int _p; } GP;
// fmt 1 nvfp4, 2 fp8, 3 bf16 (A half [M][ldx]); 4 bf16 with A f32
static void tgemm(int fmt, const void *W, int N, int K, float scale, int M, const void *A, int ldx, void *y, int ldy, int flags) {
  size_t ab = fmt == 4 ? 4 : 2, wb = fmt == 1 ? (size_t)N * K / 2 * 9 / 8 : (size_t)N * K * (fmt == 2 ? 1 : 2);
  size_t yb = ((size_t)(M - 1) * ldy + N) * ((flags & NM5_HALF_OUT) && !(flags & NM5_ACCUM) ? 2 : 4);
  rd(A, ((size_t)(M - 1) * ldx + K) * ab); wr(y, yb); if (flags & NM5_ACCUM) rd(y, yb); op();
  [enc setComputePipelineState:fmt == 1 ? T_nv : fmt == 2 ? T_fp8 : fmt == 3 ? T_bf : T_bfx];
  setb(A, 0); setw(W, wb, 1); setb(y, 2);
  GP p = {M, N, K, ldx, ldy, flags, scale, 0}; [enc setBytes:&p length:sizeof p atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
int nm5_mtl_gemm_rows(int fmt, const void *W, int N, int K, float scale, int M, const void *A, int ldx, void *y, int ldy, int flags) {
  if (M < gemm_min || !tops() || (fmt == 1 && (K % 64 || N % 16))) return 0;
  tgemm(fmt, W, N, K, scale, M, A, ldx, y, ldy, flags); return 1;
}

// Scratch is never freed, and a resident engine sees many chunk sizes: round rows up to a power of two, so that all
// outgrown buffers together are smaller than the one in use.
static size_t grow2(size_t n, size_t row) { size_t r = 64; while (r * row < n) r *= 2; return r * row; }

// Phase 6 prefill attention: rows queries (row r sees keys [0, base + r]) over the fp16 KV cache, one dispatch
// (tops.metal pf_attn) instead of per-row decode attention. Returns 0 when unavailable (caller falls back).
int nm5_mtl_attn_prefill(const float *qv, const uint16_t *Kc, const uint16_t *Vc, uint16_t *out, int nq, int nkv, int base, int rows, int ctx) {
  static uint16_t *Qh; static size_t cap;
  if (!tops() || !T_pfattn || !T_qprep) return 0;
  size_t n = (size_t)rows * nq * 128;
  if (n > cap) { cap = grow2(n, (size_t)nq * 128); Qh = nm5_mtl_alloc(cap * 4); }
  int p[4] = {rows, nq, PFF, 0};
  rd(qv, n * 4); wr(Qh, n * (PFF ? 4 : 2)); op();
  [enc setComputePipelineState:T_qprep]; setb(qv, 0); setb(Qh, 1); [enc setBytes:p length:16 atIndex:2];
  p[2] = nkv; p[3] = ctx;
  [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  static float *Kf; static size_t kcap; const void *Kuse = Kc;
  if (PFK) {   // exact fp32 widening of the visible K rows (QK^T then runs fp32 x fp32)
    if (!T_kprep) return 0;
    size_t kn = (size_t)nkv * ctx * 128; if (kn > kcap) { kcap = kn; Kf = nm5_mtl_alloc(kn * 4); }
    int kp[4] = {base + rows, nkv, ctx, 0};
    rd(Kc, (size_t)nkv * ctx * 256); wr(Kf, kn * 4); op();
    [enc setComputePipelineState:T_kprep]; setb(Kc, 0); setb(Kf, 1); [enc setBytes:kp length:16 atIndex:2];
    [enc dispatchThreads:MTLSizeMake((size_t)nkv * (base + rows) * 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    Kuse = Kf;
  }
  rd(Qh, n * (PFF ? 4 : 2)); rd(Kuse, (size_t)nkv * ctx * (PFK ? 512 : 256)); rd(Vc, (size_t)nkv * ctx * 256); wr(out, n * 2); op();
  [enc setComputePipelineState:T_pfattn]; setb(Qh, 0); setb(Kuse, 1); setb(Vc, 2); setb(out, 3);
  [enc setBytes:p length:16 atIndex:4]; [enc setBytes:&base length:4 atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake(1, (rows + PFQ * PFS - 1) / (PFQ * PFS), nq) threadsPerThreadgroup:MTLSizeMake(32 * PFS, 1, 1)];
  return 1;
}

void nm5_mtl_router_rows(const float *logit, const float *bias, uint32_t *idx, float *wt, int E, int k, float scale, int norm, int T) {
  rd(logit, (size_t)T * E * 4); rd(bias, E * 4); wr(idx, (size_t)T * 256); wr(wt, (size_t)T * 256); op();
  [enc setComputePipelineState:T_router]; setb(logit, 0); setb(bias, 1); setb(idx, 2); setb(wt, 3);
  uint32_t p[4] = {(uint32_t)E, (uint32_t)k, 0, (uint32_t)norm}; memcpy(&p[2], &scale, 4); [enc setBytes:p length:16 atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(E <= 1024 ? (E + 31) / 32 * 32 : 1024, 1, 1)];
}

// Grouped routed MoE over T rows (prefill). x half [T][L] latent; y f32 [T][L] = sum_j wt * gs_dn * Wdn relu2(gs_up * Wup x).
static uint32_t *g_moe_cnt;
const uint32_t *nm5_mtl_moe_counts(void) { return g_moe_cnt; }   // per-expert row counts of the last grouped MoE (valid after end())
void nm5_mtl_moe_grouped(const void *wbase, size_t wspan, const uint64_t *tab, const float *gs, int E,
                         const uint32_t *idx, const float *wt, int k, int I, int L, int T, const uint16_t *xh, float *y) {
  static uint32_t *cnt, *off, *perm, *inv, *work, *ind; static uint16_t *Xp, *Hh; static float *Yd; static size_t cap;
  size_t n = (size_t)T * k;
  if (n > cap) {   // scratch grows by doubling (never freed)
    size_t n = cap = grow2((size_t)T * k, k); cnt = nm5_mtl_alloc(4096 * 4); g_moe_cnt = cnt;
    work = nm5_mtl_alloc((4096 + n / 32 + 64) * 8); ind = nm5_mtl_alloc(64); off = nm5_mtl_alloc(4096 * 4); perm = nm5_mtl_alloc(n * 4); inv = nm5_mtl_alloc(n * 4);
    Xp = nm5_mtl_alloc(n * L * 2); Hh = nm5_mtl_alloc(n * I * 2); Yd = nm5_mtl_alloc(n * L * 4);
  }
  uint32_t p[4] = {(uint32_t)T, (uint32_t)k, (uint32_t)E, 0};
  rd(idx, (size_t)T * 256); wr(cnt, E * 4); wr(off, E * 4); wr(perm, n * 4); wr(inv, n * 4); op();
  [enc setComputePipelineState:T_bucket]; setb(idx, 0); setb(cnt, 1); setb(off, 2); setb(perm, 3); setb(inv, 4);
  [enc setBytes:p length:16 atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  uint32_t g[4] = {(uint32_t)n, (uint32_t)k, (uint32_t)L, 0};
  rd(xh, (size_t)T * L * 2); rd(perm, n * 4); wr(Xp, n * L * 2); op();
  [enc setComputePipelineState:T_gather]; setb(xh, 0); setb(perm, 1); setb(Xp, 2); [enc setBytes:g length:16 atIndex:3];
  [enc dispatchThreads:MTLSizeMake(n * L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  int wl = T_wlist && T_gw && E <= 4096, bm = GWBM ? GWBM : T <= BM32T ? 32 : 64;
  id<MTLComputePipelineState> gw = bm == 32 && T_gw32 ? T_gw32 : T_gw;
  if (wl) {   // phase 6: (expert, row-block) work list + indirect dispatch (balanced over hot experts)
    uint32_t wp[4] = {(uint32_t)E, (uint32_t)bm, (uint32_t)((I + 63) / 64), (uint32_t)((L + 63) / 64)};
    rd(cnt, E * 4); wr(work, (E + n / bm + 1) * 8); wr(ind, 24); op();
    [enc setComputePipelineState:T_wlist]; setb(cnt, 0); setb(work, 1); setb(ind, 2); [enc setBytes:wp length:16 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
  for (int w = 0; w < 2; w++) {   // up (N=I, K=L, relu2 half) then down (N=L, K=I, f32)
    int N = w ? L : I, K = w ? I : L;
    const void *A = w ? (void *)Hh : (void *)Xp; void *Y = w ? (void *)Yd : (void *)Hh;
    rd(A, n * K * 2); rd(tab, E * 16); rd(gs, E * 8); rd(cnt, E * 4); rd(off, E * 4); wr(Y, n * N * (w ? 4 : 2));
    if (wl) { rd(work, (E + n / bm + 1) * 8); rd(ind, 24); }
    op();
    [enc setComputePipelineState:wl ? gw : T_grouped]; setb(A, 0); setw(wbase, wspan, 1); setb(tab, 2); setb(gs, 3); setb(cnt, 4); setb(off, 5); setb(Y, 6);
    int q[4] = {N, K, w, w ? 0 : NM5_RELU2 | NM5_HALF_OUT}; [enc setBytes:q length:16 atIndex:7];
    if (wl) { setb(work, 8); NSUInteger io; id<MTLBuffer> ib = res(ind, &io);
      [enc dispatchThreadgroupsWithIndirectBuffer:ib indirectBufferOffset:io + w * 12 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; }
    else [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }
  uint32_t c[4] = {(uint32_t)T, (uint32_t)k, (uint32_t)L, 0};
  rd(Yd, n * L * 4); rd(inv, n * 4); rd(wt, (size_t)T * 256); wr(y, (size_t)T * L * 4); op();
  [enc setComputePipelineState:T_combine]; setb(Yd, 0); setb(inv, 1); setb(wt, 2); setb(y, 3); [enc setBytes:c length:16 atIndex:4];
  [enc dispatchThreads:MTLSizeMake((size_t)T * L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ---- decode (G): MTP draft head via shortlist (see draft_shortlist in nm5.metal) ----
void nm5_mtl_draft_head(const void *Wq, float qscale, const void *W8, float scale8, int V, int K, int rows,
                        const uint16_t *xh, int ldx, float *approx, uint32_t *out) {
  static float *part; static size_t partn;
  int nb = (V + 1023) / 1024; size_t need = (size_t)rows * nb * 4 * 8;
  if (need > partn) { part = nm5_mtl_alloc(need); partn = need; }   // grows outside a step only (first use)
  nm5_mtl_gemv(1, Wq, V, K, qscale, rows, xh, ldx, approx, V, 0);
  rd(approx, (size_t)rows * V * 4); rd(xh, ((size_t)(rows - 1) * ldx + K) * 2); wr(part, need); op();
  [enc setComputePipelineState:P_dsl]; setb(approx, 0); setw(W8, (size_t)V * K, 1); setb(xh, 2); setb(part, 3);
  struct { uint32_t V, K, ldx, mode; float scale; } p = {(uint32_t)V, (uint32_t)K, (uint32_t)ldx, rows == 1 ? 1u : 0u, scale8};
  [enc setBytes:&p length:sizeof p atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(nb, rows, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  rd(part, need); wr(out, rows * 4); op();
  [enc setComputePipelineState:P_dpick]; setb(part, 0); setb(out, 1);
  uint32_t n = nb * 4; [enc setBytes:&n length:4 atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

