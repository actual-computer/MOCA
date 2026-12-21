// Role G: full-token decode simulation on the GPU with real Nemotron shapes and synthetic weights.
// Runs the whole 88-layer decode step (pattern from models/nemotron-nvfp4 config order: mamba/moe/attention)
// in ONE command buffer per token through the shim, then reports GPU ms/token, tok/s and GB/s.
// Weights are random bytes (scales sanitised) - timing only; numerics are covered by `mbench check`.
// Usage: tokbench [tokens] [ctx]
#include "nm5_metal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static inline uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void fill(void *p, size_t n) { uint64_t *u = p; for (size_t i = 0; i < n / 8; i++) u[i] = rnd(); }
static void san_nv(uint8_t *W, size_t bytes, int lo) { for (size_t t = 0; t < bytes / 576; t++) for (int i = 0; i < 64; i++) W[t * 576 + 512 + i] = lo + (W[t * 576 + 512 + i] & 7); }
static void san_fp8(uint8_t *W, size_t n) { for (size_t i = 0; i < n; i++) W[i] &= 0xb7; }   // |v| <= ~0.9
static void san_bf(uint8_t *W, size_t n) { uint16_t *u = (uint16_t *)W; for (size_t i = 0; i < n / 2; i++) u[i] = (u[i] & 0x807f) | 0x3c00; } // ~|0.01|

static uint8_t *arena; static size_t used, cap;
static void *take(size_t n) { used = (used + 16383) & ~(size_t)16383; void *p = arena + used; used += n; if (used > cap) { fprintf(stderr, "arena\n"); exit(1); } return p; }

// layer pattern: read from config (layers_block_type) when available; fallback = contract counts.
static char pat[128]; static int NL;
static void load_pattern(void) {
  FILE *f = fopen("models/nemotron-nvfp4/config.json", "rb");
  if (f) {
    static char buf[1 << 20]; size_t n = fread(buf, 1, sizeof buf - 1, f); buf[n] = 0; fclose(f);
    char *p = strstr(buf, "\"layers_block_type\"");
    if (p) { p = strchr(p, '['); char *e = strchr(p, ']');
      for (; p < e; p++) if (*p == '"') { char *q = strchr(p + 1, '"'); if (!strncmp(p + 1, "mamba", 5)) pat[NL++] = 'M'; else if (!strncmp(p + 1, "moe", 3)) pat[NL++] = 'E'; else pat[NL++] = 'A'; p = q; } }
  }
  if (!NL) { fprintf(stderr, "no config pattern\n"); exit(1); }
}

int main(int argc, char **argv) {
  int ntok = argc > 1 ? atoi(argv[1]) : 20, CTX = argc > 2 ? atoi(argv[2]) : 4096;
  if (nm5_mtl_init("metal/build/nm5.metallib")) return 1;
  load_pattern();
  const int H = 4096, V = 131072, MI = 8192, NH = 128, HD = 64, NS = 128, G = 8, CD = MI + 2 * G * NS, IP = MI + CD + NH;
  const int E = 512, K = 22, I = 2688, L = 1024, SH = 5376, NQ = 32, NKV = 2;
  size_t eb = (size_t)I * L / 2 * 9 / 8, espan = (2 * eb + 16383) / 16384 * 16384;
  int nm = 0, ne = 0, na = 0; for (int i = 0; i < NL; i++) nm += pat[i] == 'M', ne += pat[i] == 'E', na += pat[i] == 'A';
  int NPOOL = 3;
  size_t sz_in = (size_t)IP * H, sz_out = (size_t)H * MI, sz_q = (size_t)H * H, sz_kv = 256 * H;
  size_t sz_g = (size_t)E * H * 2, sz_fc1 = (size_t)L * H * 2, sz_fc2 = (size_t)H * L * 2;
  size_t sz_shu = (size_t)SH * H / 2 * 9 / 8, sz_shd = (size_t)H * SH / 2 * 9 / 8, sz_lm = (size_t)V * H;
  cap = nm * (sz_in + sz_out) + ne * (sz_g + sz_fc1 + sz_fc2 + sz_shu + sz_shd) + na * (2 * sz_q + 2 * sz_kv) + sz_lm + (size_t)NPOOL * E * espan + ((size_t)NL + 16) * 6 * 16384;
  printf("pattern %d layers: %d mamba, %d moe, %d attn; synthetic arena %.2f GB\n", NL, nm, ne, na, cap / 1e9);
  // weights arena: one region (zero-copy wrap of an anonymous mapping, same path as the model mmap)
  arena = nm5_mtl_alloc(cap);
  if (!arena) return 1;
  // expert pools are wrapped as their own regions so moe_gpu offsets start at 0
  uint8_t *pool[3]; for (int i = 0; i < NPOOL; i++) { pool[i] = take((size_t)E * espan); }
  struct { uint8_t *in, *out, *q, *k, *v, *o, *g, *fc1, *fc2, *shu, *shd; int pool; } Ly[128];
  for (int i = 0; i < NL; i++) {
    if (pat[i] == 'M') { Ly[i].in = take(sz_in); Ly[i].out = take(sz_out); }
    else if (pat[i] == 'A') { Ly[i].q = take(sz_q); Ly[i].k = take(sz_kv); Ly[i].v = take(sz_kv); Ly[i].o = take(sz_q); }
    else { Ly[i].g = take(sz_g); Ly[i].fc1 = take(sz_fc1); Ly[i].fc2 = take(sz_fc2); Ly[i].shu = take(sz_shu); Ly[i].shd = take(sz_shd); Ly[i].pool = i % NPOOL; }
  }
  uint8_t *lm = take(sz_lm);
  fprintf(stderr, "filling %.1f GB...\n", used / 1e9);
  fill(arena, used);
  for (int i = 0; i < NL; i++) {
    if (pat[i] == 'M') { san_fp8(Ly[i].in, sz_in); san_fp8(Ly[i].out, sz_out); }
    else if (pat[i] == 'A') { san_fp8(Ly[i].q, sz_q); san_fp8(Ly[i].k, sz_kv); san_fp8(Ly[i].v, sz_kv); san_fp8(Ly[i].o, sz_q); }
    else { san_bf(Ly[i].g, sz_g); san_bf(Ly[i].fc1, sz_fc1); san_bf(Ly[i].fc2, sz_fc2); san_nv(Ly[i].shu, sz_shu, 0x18); san_nv(Ly[i].shd, sz_shd, 0x18); }
  }
  for (int p = 0; p < NPOOL; p++) san_nv(pool[p], (size_t)E * espan, 0x18);
  san_fp8(lm, sz_lm);
  // expert tables: tab[e] = {up off, down off} from pool base; gs = {up gs, down gs}
  uint64_t *tab = nm5_mtl_alloc(E * 16); float *gs = nm5_mtl_alloc(E * 8);
  for (int e = 0; e < E; e++) { tab[2 * e] = e * espan + eb; tab[2 * e + 1] = e * espan; gs[2 * e] = 1.0f; gs[2 * e + 1] = 1.0f; }
  // state + scratch
  float *x = nm5_mtl_alloc(H * 4), *zx = nm5_mtl_alloc(IP * 4), *xbc = nm5_mtl_alloc(CD * 4), *dts = nm5_mtl_alloc(NH * 4), *ys = nm5_mtl_alloc(MI * 4);
  float *ssm = nm5_mtl_alloc((size_t)nm * NH * HD * NS * 4), *cst = nm5_mtl_alloc((size_t)nm * 3 * CD * 4);
  float *cw = nm5_mtl_alloc(CD * 16), *cb = nm5_mtl_alloc(CD * 4), *dtb = nm5_mtl_alloc(NH * 4), *A = nm5_mtl_alloc(NH * 4), *Dp = nm5_mtl_alloc(NH * 4);
  float *nw = nm5_mtl_alloc(MI * 4), *logit = nm5_mtl_alloc(E * 4), *bias = nm5_mtl_alloc(E * 4), *wt = nm5_mtl_alloc(64 * 4), *r = nm5_mtl_alloc(L * 4);
  float *qv = nm5_mtl_alloc(H * 4), *kk = nm5_mtl_alloc(256 * 4), *vv = nm5_mtl_alloc(256 * 4), *logits = nm5_mtl_alloc(V * 4);
  uint32_t *idx = nm5_mtl_alloc(64 * 4);
  uint16_t *xh = nm5_mtl_alloc(MI * 2), *lat = nm5_mtl_alloc(L * 2), *lat2 = nm5_mtl_alloc(L * 2), *hb = nm5_mtl_alloc(K * I * 2), *sh = nm5_mtl_alloc(SH * 2), *ah = nm5_mtl_alloc(H * 2);
  uint16_t *Kc = nm5_mtl_alloc((size_t)na * NKV * CTX * 256), *Vc = nm5_mtl_alloc((size_t)na * NKV * CTX * 256);
  for (int i = 0; i < CD * 4; i++) cw[i] = 0.1f;
  for (int i = 0; i < NH; i++) { A[i] = -1; Dp[i] = 1; dtb[i] = -2; }
  for (int i = 0; i < MI; i++) nw[i] = 1;
  for (int i = 0; i < E; i++) bias[i] = (rnd() % 1000) * 1e-4f;
  for (int i = 0; i < H; i++) x[i] = ((int)(rnd() % 2001) - 1000) * 1e-3f;
  // bytes read per token (weights + ssm r/w + kv at the attended length)
  int pos0 = CTX - ntok - 1;
  double wbytes = nm * (double)(sz_in + sz_out) + ne * (double)(sz_g + sz_fc1 + sz_fc2 + sz_shu + sz_shd + K * 2.0 * eb) + na * (2.0 * sz_q + 2 * sz_kv) + sz_lm;
  double sbytes = nm * 2.0 * NH * HD * NS * 4;
  double best = 1e30, sum = 0, wbest = 1e30, wsum = 0; int nd, nb;
  for (int t = 0; t < ntok; t++) {
    int pos = pos0 + t;
    double w0 = now();
    nm5_mtl_begin();
    int mi = 0, ai = 0;
    const char *only = getenv("NM5_ONLY");
    for (int i = 0; i < NL; i++) {
      if (only && !strchr(only, pat[i])) continue;
      nm5_mtl_rmsnorm_h(x, nw, xh, H, 1e-5f);
      if (pat[i] == 'M') {
        nm5_mtl_fp8(Ly[i].in, IP, H, 1.0f, xh, zx, 0);
        nm5_mtl_mamba_conv(zx, cst + (size_t)mi * 3 * CD, cw, cb, xbc, dtb, dts, MI, CD, NH);
        nm5_mtl_mamba_ssm(ssm + (size_t)mi * NH * HD * NS, xbc, dts, A, Dp, zx, ys, NH, HD, NS, G);
        nm5_mtl_group_rmsnorm_h(ys, nw, xh, MI, MI / G, 1e-5f);
        nm5_mtl_fp8(Ly[i].out, H, MI, 1e-3f, xh, x, NM5_ACCUM);
        mi++;
      } else if (pat[i] == 'A') {
        nm5_mtl_fp8(Ly[i].q, H, H, 1.0f, xh, qv, 0);
        nm5_mtl_fp8(Ly[i].k, 256, H, 1.0f, xh, kk, 0);
        nm5_mtl_fp8(Ly[i].v, 256, H, 1.0f, xh, vv, 0);
        uint16_t *Kl = Kc + (size_t)ai * NKV * CTX * 128, *Vl = Vc + (size_t)ai * NKV * CTX * 128;
        nm5_mtl_kv_append(kk, vv, Kl, Vl, NKV, pos, CTX);
        nm5_mtl_attn(qv, Kl, Vl, ah, NQ, NKV, pos + 1, CTX);
        nm5_mtl_fp8(Ly[i].o, H, H, 1e-3f, ah, x, NM5_ACCUM);
        ai++;
      } else {
        // issue order = concurrency waves: {gate, fc1, shared-up} -> {router, shared-down} -> segs -> up -> down
        nm5_mtl_bf16(Ly[i].g, E, H, 1.0f, xh, logit, 0);
        nm5_mtl_bf16(Ly[i].fc1, L, H, 1.0f, xh, lat, NM5_HALF_OUT);
        nm5_mtl_nvfp4(Ly[i].shu, SH, H, 1.0f, xh, sh, NM5_RELU2 | NM5_HALF_OUT);
        nm5_mtl_router(logit, bias, idx, wt, E, K, 5.0f, 1);
        nm5_mtl_nvfp4(Ly[i].shd, H, SH, 1e-3f, sh, x, NM5_ACCUM);
        nm5_mtl_moe_gpu(pool[Ly[i].pool], (size_t)E * espan, tab, gs, E, idx, wt, K, I, L, lat, hb, r, 0);
        nm5_mtl_f32_to_h(r, lat2, L);
        nm5_mtl_bf16(Ly[i].fc2, H, L, 1e-3f, lat2, x, NM5_ACCUM);
      }
    }
    if (!only || strchr(only, 'L')) { nm5_mtl_rmsnorm_h(x, nw, xh, H, 1e-5f);
    nm5_mtl_fp8(lm, V, H, 1.0f, xh, logits, 0); }
    nm5_mtl_end();
    double ms = nm5_mtl_last_gpu_ms(), wms = (now() - w0) * 1e3;
    if (t >= 2) { wsum += wms; if (wms < wbest) wbest = wms; }
    if (t >= 2) { sum += ms; if (ms < best) best = ms; }
    if (t == 0) { nm5_mtl_stats(&nd, &nb); printf("per token: %d dispatches, %d barriers\n", nd, nb); }
  }
  int n = ntok - 2;
  double tot = wbytes + sbytes;
  printf("bytes/token %.3f GB (weights %.3f, ssm r/w %.3f; kv excluded)\n", tot / 1e9, wbytes / 1e9, sbytes / 1e9);
  printf("GPU ms/token best %.3f mean %.3f  -> %.1f tok/s best, %.1f mean;  %.0f GB/s best (%.1f%% of 587.3)\n",
         best, sum / n, 1e3 / best, 1e3 / (sum / n), tot / best / 1e6, tot / best / 1e6 / 587.3 * 100);
  printf("wall ms/token (encode+commit+wait) best %.3f mean %.3f -> %.1f tok/s mean\n", wbest, wsum / n, 1e3 / (wsum / n));
  int bad = 0; for (int i = 0; i < 16; i++) bad |= !isfinite(logits[i]);
  printf("logits[0..3] %g %g %g %g %s\n", logits[0], logits[1], logits[2], logits[3], bad ? "(non-finite)" : "");
  return 0;
}
