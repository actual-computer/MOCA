// nemotron-m5 vision-tower GPU ops (role G). Source vis.metal is embedded (build/vis_src.h) and compiled
// at runtime as Metal 4 (MetalPerformancePrimitives matmul2d). All pointers must come from nm5_mtl_alloc or
// the wrapped model map (resolved through nm5_mtl_resolve). One serial encoder: dispatches run in order.
#import <Metal/Metal.h>
#include "nm5_metal.h"
#include "nm5_vis.h"
#include "build/vis_src.h"
#include <stdio.h>
#include <stdlib.h>

void *nm5_mtl_resolve(const void *p, size_t n, size_t *off);
void *nm5_mtl_device(void);

static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLCommandBuffer> cb;
static id<MTLComputeCommandEncoder> enc;
static id<MTLComputePipelineState> P_gf, P_gh, P_qkf, P_qkh, P_pvf, P_pvh, P_norm, P_bias, P_splf, P_splh, P_smax, P_merge, P_shuf, P_flash;
static double last_ms; static int FAQ = 32;

static id<MTLComputePipelineState> pso(id<MTLLibrary> lib, const char *n) {
  NSError *e = nil; id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:n]];
  if (!f) { fprintf(stderr, "vis: no function %s\n", n); return nil; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
  if (!p) fprintf(stderr, "vis: pso %s: %s\n", n, e.localizedDescription.UTF8String);
  return p;
}

int nm5_vis_init(void) {
  if (P_gf) return 0;
  NSDate *t0 = [NSDate date];
  dev = (__bridge id<MTLDevice>)nm5_mtl_device();
  if (!dev) return -1;
  q = [dev newCommandQueue];
  NSString *src = [[NSString alloc] initWithBytes:vis_metal length:vis_metal_len encoding:NSUTF8StringEncoding];
  MTLCompileOptions *o = [MTLCompileOptions new];
  o.languageVersion = (MTLLanguageVersion)0x40000;   // MTLLanguageVersion4_0 (absent from the installed SDK headers)
  NSError *e = nil; id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&e];
  if (!lib) { fprintf(stderr, "vis: compile: %s\n", e.localizedDescription.UTF8String); return -1; }
  P_gf = pso(lib, "vgemm_f"); P_gh = pso(lib, "vgemm_h"); P_qkf = pso(lib, "attn_qk_f"); P_qkh = pso(lib, "attn_qk_h");
  P_pvf = pso(lib, "attn_pv_f"); P_pvh = pso(lib, "attn_pv_h"); P_norm = pso(lib, "norm_rows"); P_bias = pso(lib, "bias_act");
  P_splf = pso(lib, "qkv_split_f"); P_splh = pso(lib, "qkv_split_h"); P_smax = pso(lib, "softmax_rows");
  P_merge = pso(lib, "merge_heads"); P_shuf = pso(lib, "pixel_shuffle"); { const char *fv = getenv("NM5_VIS_FA"); char b[64]; snprintf(b, 64, "flash_attn_%s", fv ? fv : "32_64"); P_flash = pso(lib, b);
    FAQ = atoi(b + 11); }
  if (getenv("NM5_DBG")) fprintf(stderr, "vis: runtime compile %.0f ms\n", -[t0 timeIntervalSinceNow] * 1e3);
  return P_gf && P_norm && P_smax && P_shuf ? 0 : -1;
}

static void setb(const void *p, size_t n, int i) {
  size_t o; id<MTLBuffer> b = (__bridge id<MTLBuffer>)nm5_mtl_resolve(p, n, &o); [enc setBuffer:b offset:o atIndex:i];
}
static void set4(int a, int b, int c, int d, int i) { int v[4] = {a, b, c, d}; [enc setBytes:v length:16 atIndex:i]; }
static void lin(id<MTLComputePipelineState> p, size_t n) {
  [enc setComputePipelineState:p];
  [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void nm5_vis_begin(void) { cb = [q commandBuffer]; enc = [cb computeCommandEncoder]; }
double nm5_vis_end(void) {
  [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
  if (cb.error) fprintf(stderr, "vis: command buffer error: %s\n", cb.error.localizedDescription.UTF8String);
  last_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3; enc = nil; cb = nil; return last_ms;
}
// split the encoding into several command buffers (keeps each under the GPU watchdog)
void nm5_vis_flush(void) { [enc endEncoding]; [cb commit]; cb = [q commandBuffer]; enc = [cb computeCommandEncoder]; }

void nm5_vis_gemm(const void *A, int ah, int M, int K, const void *W, int N, float *C) {
  [enc setComputePipelineState:ah ? P_gh : P_gf];
  setb(A, (size_t)M * K * (ah ? 2 : 4), 0); setb(W, (size_t)N * K * 2, 1); setb(C, (size_t)M * N * 4, 2); set4(M, N, K, 0, 3);
  [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
void nm5_vis_bias_act(float *y, const float *b, float *x, uint16_t *yh, int M, int N, int act) {
  setb(y, (size_t)M * N * 4, 0); setb(b, (size_t)N * 4, 1); setb(x ? (void *)x : (void *)y, 4, 2); setb(yh ? (void *)yh : (void *)y, 2, 3);
  set4(N, act, x != NULL, yh != NULL, 4); lin(P_bias, (size_t)M * N);
}
void nm5_vis_norm(const float *x, const float *w, const float *b, void *y, int oh, int rows, int n, int rms, float eps) {
  [enc setComputePipelineState:P_norm];
  setb(x, (size_t)rows * n * 4, 0); setb(w, (size_t)n * 4, 1); setb(b ? b : w, 4, 2); setb(y, (size_t)rows * n * (oh ? 2 : 4), 3);
  set4(n, rms, oh, 0, 4); [enc setBytes:&eps length:4 atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
// qkv [T,3C] f32 -> attention output att [T,C] f32. Scratch: Qh/Kh/Vh (T*C elements each, f32 or half), S [NH*T*T] f32,
// Ph (half [NH*T*T]) used when ph, Oh [T*C] f32.
void nm5_vis_attn(const float *qkv, const float *bias, int T, int C, int NH, int qh, int ph,
                  void *Qb, void *Kb, void *Vb, float *S, uint16_t *Ph, float *Oh, float *att) {
  int hd = C / NH; size_t es = qh ? 2 : 4; float sc = 1.f / sqrtf((float)hd);
  setb(qkv, (size_t)T * 3 * C * 4, 0); setb(bias, (size_t)3 * C * 4, 1); setb(Qb, (size_t)T * C * es, 2); setb(Kb, (size_t)T * C * es, 3);
  setb(Vb, (size_t)T * C * es, 4); set4(T, C, hd, 0, 5); [enc setBytes:&sc length:4 atIndex:6]; lin(qh ? P_splh : P_splf, (size_t)T * 3 * C);
  if (!qh && !ph && hd == 80 && P_flash && !getenv("NM5_VIS_NOFLASH")) {
    [enc setComputePipelineState:P_flash];
    setb(Qb, (size_t)T * C * 4, 0); setb(Kb, (size_t)T * C * 4, 1); setb(Vb, (size_t)T * C * 4, 2); setb(Oh, (size_t)T * C * 4, 3);
    set4(T, hd, 0, 0, 4);
    [enc dispatchThreadgroups:MTLSizeMake(1, (T + FAQ - 1) / FAQ, NH) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    setb(Oh, (size_t)T * C * 4, 0); setb(att, (size_t)T * C * 4, 1); set4(T, C, hd, 0, 2); lin(P_merge, (size_t)T * C);
    return;
  }
  [enc setComputePipelineState:qh ? P_qkh : P_qkf];
  setb(Qb, (size_t)T * C * es, 0); setb(Kb, (size_t)T * C * es, 1); setb(S, (size_t)NH * T * T * 4, 2); set4(T, hd, 0, 0, 3);
  [enc dispatchThreadgroups:MTLSizeMake((T + 63) / 64, (T + 127) / 128, NH) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [enc setComputePipelineState:P_smax];
  setb(S, (size_t)NH * T * T * 4, 0); setb(ph ? (void *)Ph : (void *)S, 2, 1); set4(T, ph, 0, 0, 2);
  [enc dispatchThreadgroups:MTLSizeMake((size_t)NH * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  // P.V: P half needs V half; P f32 needs V f32
  [enc setComputePipelineState:ph ? P_pvh : P_pvf];
  setb(ph ? (void *)Ph : (void *)S, (size_t)NH * T * T * (ph ? 2 : 4), 0); setb(Vb, (size_t)T * C * es, 1); setb(Oh, (size_t)T * C * 4, 2);
  set4(T, hd, 0, 0, 3);
  [enc dispatchThreadgroups:MTLSizeMake((hd + 63) / 64, (T + 127) / 128, NH) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  setb(Oh, (size_t)T * C * 4, 0); setb(att, (size_t)T * C * 4, 1); set4(T, C, hd, 0, 2); lin(P_merge, (size_t)T * C);
}
void nm5_vis_shuffle(const float *f, float *ps, int rows, int cols, int C) {
  int nout = rows / 2 * (cols / 2);
  setb(f, (size_t)rows * cols * C * 4, 0); setb(ps, (size_t)nout * 4 * C * 4, 1); set4(cols, C, nout, 0, 2);
  lin(P_shuf, (size_t)nout * 4 * C);
}
