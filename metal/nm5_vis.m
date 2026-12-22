// nemotron-m5 vision-tower GPU ops (role G). Source vis.metal is embedded (build/vis_src.h) and compiled
// at runtime as Metal 4 (MetalPerformancePrimitives matmul2d). All pointers must come from nm5_mtl_alloc or
// the wrapped model map (resolved through nm5_mtl_resolve). One serial encoder: dispatches run in order.
#import <Metal/Metal.h>
#include "nm5_metal.h"
#include "nm5_vis.h"
#include "build/vis_src.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *nm5_mtl_resolve(const void *p, size_t n, size_t *off);
void *nm5_mtl_device(void);

static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLCommandBuffer> cb;
static id<MTLComputeCommandEncoder> enc;
static id<MTLComputePipelineState> P_gf, P_gh, P_qkf, P_qkh, P_pvf, P_pvh, P_norm, P_bias, P_splf, P_splh, P_smax, P_merge, P_shuf, P_flash, P_flashh, P_splm;
static int FAHQ = 64, FAHS = 4, ATT_H = 0, SGM = -1, SGQ = 16, SGS = 4; static id<MTLComputePipelineState> P_sg, P_csum, P_cmean, P_mergemu; static id<MTLBuffer> Bpart, Bmu; static int CENTER = 0; static unsigned long long HMASK = ~0ull; static int CURL = 0;
void nm5_vis_set_layer(int L) { CURL = L; }
static double last_ms; static int FAQ = 32, GBM = 128, GBN = 64, GSG = 4;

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
  P_gf = pso(lib, "vgemm_f");
  { const char *g = getenv("NM5_VIS_GEMM"); if (g) { char b[64]; snprintf(b, 64, "vgemm_f_%s", g); id<MTLComputePipelineState> p = pso(lib, b);
      if (p) { P_gf = p; sscanf(g, "%d_%d_%d", &GBM, &GBN, &GSG); } } } P_gh = pso(lib, "vgemm_h"); P_qkf = pso(lib, "attn_qk_f"); P_qkh = pso(lib, "attn_qk_h");
  P_pvf = pso(lib, "attn_pv_f"); P_pvh = pso(lib, "attn_pv_h"); P_norm = pso(lib, "norm_rows"); P_bias = pso(lib, "bias_act");
  P_splf = pso(lib, "qkv_split_f"); P_splh = pso(lib, "qkv_split_h"); P_smax = pso(lib, "softmax_rows");
  P_merge = pso(lib, "merge_heads"); P_splm = pso(lib, "qkv_split_m"); P_csum = pso(lib, "kv_colsum"); P_cmean = pso(lib, "kv_colmean"); P_mergemu = pso(lib, "merge_heads_mu");
  if (getenv("NM5_VIS_CENTER")) CENTER = atoi(getenv("NM5_VIS_CENTER"));
  if (getenv("NM5_VIS_ATTMASK")) HMASK = strtoull(getenv("NM5_VIS_ATTMASK"), 0, 0);
  Bpart = [dev newBufferWithLength:64 * 2 * 4096 * 4 options:MTLResourceStorageModePrivate]; Bmu = [dev newBufferWithLength:2 * 4096 * 4 options:MTLResourceStorageModePrivate]; P_shuf = pso(lib, "pixel_shuffle"); { const char *fv = getenv("NM5_VIS_FA"); char b[64]; snprintf(b, 64, "flash_attn_%s", fv ? fv : "32_64"); P_flash = pso(lib, b);
    FAQ = atoi(b + 11); }
  { const char *fv = getenv("NM5_VIS_FAH"); char b[64]; const char *a = getenv("NM5_VIS_ATT"); if (a) ATT_H = a[0] == 'h' ? 1 : a[0] == 'q' ? 2 : a[0] == 'p' ? 3 : 0;
    const char *nm[4] = {"h", "h", "hf", "fh"};   // 1: Q/K/V/P half; 2 (q): Q/K half, V/P f32; 3 (p): Q/K f32, V/P half
    snprintf(b, 64, "flash_attn_%s_%s", nm[ATT_H], fv ? fv : "64_64_4"); P_flashh = ATT_H ? pso(lib, b) : nil;
    int fq = 0, fk = 0, fs = 0; sscanf(b + 12 + strlen(nm[ATT_H]), "%d_%d_%d", &fq, &fk, &fs); FAHQ = fq; FAHS = fs;
    // NM5_VIS_SG=<prec>_<FQ>_<FK>_<NSG> (prec h|f|fh|hf: Q/K then V/P): per-simdgroup flash kernel; "0" disables
    const char *sv = getenv("NM5_VIS_SG"); if (!sv) sv = "0";   // fp32 flash_attn (below) is fastest at fp32; half variants fail the 1e-4 parity
    if (strcmp(sv, "0")) { char pr[8] = {0}; int k2 = 0; if (sscanf(sv, "%7[hf]_%d_%d_%d", pr, &SGQ, &k2, &SGS) == 4 && strlen(pr) == 3) {
        snprintf(b, 64, "flash_sg%s", sv); P_sg = pso(lib, b);   // pr = precision of Q, K, V/P
        SGM = (pr[0] == 'f' ? 1 : 0) | (pr[1] == 'f' ? 8 : 0) | (pr[2] == 'f' ? 2 : 0); } } }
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
  int bm = ah ? 128 : GBM, bn = ah ? 64 : GBN, sg = ah ? 4 : GSG;
  [enc dispatchThreadgroups:MTLSizeMake((N + bn - 1) / bn, (M + bm - 1) / bm, 1) threadsPerThreadgroup:MTLSizeMake(32 * sg, 1, 1)];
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
  int hd = C / NH; float sc = 1.f / sqrtf((float)hd);
  if (!qh && !ph && hd == 80 && P_sg && SGM >= 0 && ((HMASK >> (CURL & 63)) & 1)) {   // per-simdgroup flash attention, base-2 softmax
    float sc2 = sc * 1.4426950408889634f; size_t eq = SGM & 1 ? 4 : 2, ek = SGM & 8 ? 4 : 2, ev = SGM & 2 ? 4 : 2; int cen = CENTER && C <= 4096;
    if (cen) {
      [enc setComputePipelineState:P_csum]; setb(qkv, (size_t)T * 3 * C * 4, 0); [enc setBuffer:Bpart offset:0 atIndex:1]; set4(T, C, 64, 0, 2);
      [enc dispatchThreads:MTLSizeMake(2 * C, 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc setBuffer:Bpart offset:0 atIndex:0]; setb(bias, (size_t)3 * C * 4, 1); [enc setBuffer:Bmu offset:0 atIndex:2]; set4(T, C, 64, 0, 3);
      lin(P_cmean, 2 * C);
    }
    setb(qkv, (size_t)T * 3 * C * 4, 0); setb(bias, (size_t)3 * C * 4, 1); setb(Qb, (size_t)T * C * eq, 2); setb(Kb, (size_t)T * C * ek, 3);
    setb(Vb, (size_t)T * C * ev, 4); set4(T, C, hd, SGM | (cen ? 4 : 0), 5); [enc setBytes:&sc2 length:4 atIndex:6]; [enc setBuffer:Bmu offset:0 atIndex:7];
    lin(P_splm, (size_t)T * 3 * C);
    [enc setComputePipelineState:P_sg];
    setb(Qb, (size_t)T * C * eq, 0); setb(Kb, (size_t)T * C * ek, 1); setb(Vb, (size_t)T * C * ev, 2); setb(Oh, (size_t)T * C * 4, 3);
    set4(T, hd, 0, 0, 4);
    [enc dispatchThreadgroups:MTLSizeMake(1, (T + SGQ * SGS - 1) / (SGQ * SGS), NH) threadsPerThreadgroup:MTLSizeMake(32 * SGS, 1, 1)];
    setb(Oh, (size_t)T * C * 4, 0); setb(att, (size_t)T * C * 4, 1); set4(T, C, hd, 0, 2);
    if (cen) { [enc setBuffer:Bmu offset:0 atIndex:3]; lin(P_mergemu, (size_t)T * C); } else lin(P_merge, (size_t)T * C);
    return;
  }
  if (!qh && !ph && hd == 80 && ATT_H && P_flashh) {   // half Q/K/V flash attention, base-2 softmax
    float sc2 = sc * 1.4426950408889634f; size_t eq = ATT_H == 3 ? 4 : 2, ev = ATT_H == 2 ? 4 : 2;
    setb(qkv, (size_t)T * 3 * C * 4, 0); setb(bias, (size_t)3 * C * 4, 1); setb(Qb, (size_t)T * C * eq, 2); setb(Kb, (size_t)T * C * eq, 3);
    setb(Vb, (size_t)T * C * ev, 4); set4(T, C, hd, ATT_H == 1 ? 0 : ATT_H == 2 ? 2 : 9, 5); [enc setBytes:&sc2 length:4 atIndex:6]; [enc setBuffer:Bmu offset:0 atIndex:7]; lin(P_splm, (size_t)T * 3 * C);
    [enc setComputePipelineState:P_flashh];
    setb(Qb, (size_t)T * C * eq, 0); setb(Kb, (size_t)T * C * eq, 1); setb(Vb, (size_t)T * C * ev, 2); setb(Oh, (size_t)T * C * 4, 3);
    set4(T, hd, 0, 0, 4);
    [enc dispatchThreadgroups:MTLSizeMake(1, (T + FAHQ - 1) / FAHQ, NH) threadsPerThreadgroup:MTLSizeMake(32 * FAHS, 1, 1)];
    setb(Oh, (size_t)T * C * 4, 0); setb(att, (size_t)T * C * 4, 1); set4(T, C, hd, 0, 2); lin(P_merge, (size_t)T * C);
    return;
  }
  size_t es = qh ? 2 : 4;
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
