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
static int NV_SG = 8;
static id<MTLComputePipelineState> P_nv, P_fp8, P_bf, P_rms, P_grms, P_conv, P_ssm, P_route, P_kv, P_attn, P_cvt, P_add, P_moeseg, P_amerge;
// per-command-buffer argument scratch for MoE segment tables (ring)
static uint8_t *argmem; static id<MTLBuffer> argbuf; static size_t argoff;
#define ARGSZ (4u << 20)

static id<MTLComputePipelineState> pso(id<MTLLibrary> lib, const char *name) {
  NSError *e = nil;
  id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!f) { fprintf(stderr, "metal: no function %s\n", name); return nil; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
  if (!p) fprintf(stderr, "metal: pso %s: %s\n", name, e.localizedDescription.UTF8String);
  return p;
}

int nm5_mtl_init(const char *path) {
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
  if (getenv("NM5_NV_SG")) NV_SG = atoi(getenv("NM5_NV_SG"));
  argmem = nm5_mtl_alloc(ARGSZ);
  for (int i = 0; i < nR; i++) if ((uintptr_t)argmem == R[i].base) argbuf = R[i].buf;
  return P_nv && P_fp8 && P_bf && P_ssm && P_attn ? 0 : -1;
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
  cb = [q commandBufferWithUnretainedReferences];
  enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  argoff = 0; npr = npw = nor = now_ = 0;
}
void nm5_mtl_end(void) {
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) fprintf(stderr, "metal: %s\n", cb.error.localizedDescription.UTF8String);
  last_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
  enc = nil; cb = nil;
}
double nm5_mtl_last_gpu_ms(void) { return last_ms; }

static void *argalloc(size_t n, NSUInteger *off) {
  argoff = (argoff + 63) & ~(size_t)63;
  if (argoff + n > ARGSZ) { fprintf(stderr, "metal: arg ring full\n"); abort(); }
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

static void rowgemv(id<MTLComputePipelineState> P, const void *W, int N, int K, float scale, const uint16_t *xh, void *y, int flags) {
  rd(xh, (size_t)K * 2); wr(y, (size_t)N * ((flags & NM5_HALF_OUT) ? 2 : 4)); if (flags & NM5_ACCUM) rd(y, (size_t)N * 4); op();
  [enc setComputePipelineState:P];
  setw(W, (size_t)N * K * (P == P_bf ? 2 : 1), 0); setb(xh, 1); setb(y, 2); setb(y, 3);
  uint32_t p[4] = {(uint32_t)N, (uint32_t)K, (uint32_t)flags, 0}; memcpy(&p[3], &scale, 4);
  [enc setBytes:p length:16 atIndex:4];
  int rows_per_tg = 8 * 2;   // 8 simdgroups x 2 rows
  [enc dispatchThreadgroups:MTLSizeMake((N + rows_per_tg - 1) / rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
