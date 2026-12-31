// Metal backend (NM5_BACKEND=metal): the whole token step on the GPU through role G's shim
// (metal/nm5_metal.h), weights zero-copy from the model mmap. Phase 3:
// - T-row forward (T <= TMAX) with multi-row GEMVs that read each weight once for all rows:
//   batched prefill (chunks of TMAX) and MTP verify (T=2).
// - Mamba SSM/conv state double-buffered per layer: a T=2 verify writes the state after row 0 in
//   place (checkpoint) and the final state to the other buffer; accept = flip, reject = keep (no copy).
// - Greedy decode pipelined: argmax + embedding gather on the GPU, token t+1 encoded and committed
//   while token t runs. MTP speculative decode fully on the GPU (verify + draft in one command buffer).
// - GEMVs dispatch on tensor format (nvfp4 / fp8 / bf16), so requant variants (models/packed-d1) run as is.
#ifdef HAVE_METAL
#include "engine.h"
#include "../metal/nm5_metal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define TMAX 16

typedef struct {
  float *normw, *convw, *convb, *dtb, *A, *D, *gnw, *gb;
  uint64_t *tab; float *gs; const uint8_t *ebase; size_t espan;
  float *ssm[3], *cst[3]; int cur; uint16_t *Kc, *Vc;   // 3 state buffers: in place / after row 1 / final
} mlayer;

static struct {
  int mhead1, pmax, ok, ctx, XW, ck2, kdraft, ovf, tmax, gatef, munion, skip_conv, skip_gn; mlayer *L, M[2]; float *normf, *enorm, *hnorm, *fnorm;
  float *x, *x2, *xf, *zx, *xbc, *dts, *ys, *logit, *wt, *r, *qv, *kk, *vv, *logits[2], *mlogits, *part, *mx, *mt, *mh;
  uint32_t *idx, *tok[4], *am, *mtok, *mdraft, *ovl, *mdraft2; double ovl_sum, ovl_n, ch_n, ch_ok; int chain;
  uint16_t *xh, *lat, *lat2, *hb, *sh, *ah;
  float ovf_max; double gpu_ms;
  int d3_off; void *dq; float dqs; int dq_on, dchk; uint32_t *mchk; double dchk_n, dchk_bad;   // draft head shortlist (NVFP4 copy)
} G;

static float *dup_f(const float *src, int n) { float *p = nm5_mtl_alloc((size_t)n * 4); memcpy(p, src, (size_t)n * 4); return p; }

static void setup_layer(model *m, layer *l, mlayer *g, int ctx) {
  int H = m->H;
  if (!l->normw) l->normw = f32_copy(l->norm);
  g->normw = dup_f(l->normw, H);
  if (l->type == L_MAMBA) {
    g->convw = dup_f(l->convw, m->conv_dim * m->d_conv); g->convb = dup_f(l->convb, m->conv_dim);
    g->dtb = dup_f(l->dtb, m->m_heads); g->A = dup_f(l->A, m->m_heads); g->D = dup_f(l->Dv, m->m_heads);
    g->gnw = dup_f(l->gnormw, m->m_inner);
    for (int b = 0; b < 3; b++) {
      g->ssm[b] = nm5_mtl_alloc((size_t)m->m_heads * m->m_head_dim * m->d_state * 4);
      g->cst[b] = nm5_mtl_alloc((size_t)(m->d_conv - 1) * m->conv_dim * 4);
    }
  } else if (l->type == L_ATTN) {
    g->Kc = nm5_mtl_alloc((size_t)m->n_kv * ctx * m->head_dim * 2);
    g->Vc = nm5_mtl_alloc((size_t)m->n_kv * ctx * m->head_dim * 2);
  } else {
    int E = m->n_experts;
    g->gb = dup_f(l->gateb, E);
    const uint8_t *lo = l->ex_up[0]->data, *hi = lo;
    for (int e = 0; e < E; e++) {
      const uint8_t *a = l->ex_up[e]->data, *b = l->ex_down[e]->data;
      if (a < lo) lo = a; if (b < lo) lo = b;
      if (a + l->ex_up[e]->nbytes > hi) hi = a + l->ex_up[e]->nbytes;
      if (b + l->ex_down[e]->nbytes > hi) hi = b + l->ex_down[e]->nbytes;
    }
    g->ebase = lo; g->espan = hi - lo;
    g->tab = nm5_mtl_alloc((size_t)E * 16); g->gs = nm5_mtl_alloc((size_t)E * 8);
    for (int e = 0; e < E; e++) {
      g->tab[2 * e] = l->ex_up[e]->data - lo; g->tab[2 * e + 1] = l->ex_down[e]->data - lo;
      g->gs[2 * e] = l->ex_up[e]->scale; g->gs[2 * e + 1] = l->ex_down[e]->scale;
    }
  }
}


static void layers(model *m, float *x, int T, int pos, int ck);
static void draft_q_build(model *m);
static void head(model *m, const float *x, const float *nw, int rows, float *logits);
// Warm-up: one T=1 pass over every layer (GPU page residency of the wrapped mmap costs ~1-2 s on first
// use), then clear the GPU state. NM5_NOWARM=1 skips it.
static void warmup(model *m) {
  double t0 = now_s();
  if (!getenv("NM5_WARM_LAYERS")) { nm5_mtl_begin(); nm5_mtl_touch(m->map, m->map_bytes / 16384 * 16384); nm5_mtl_end(); }
  nm5_mtl_begin(); memset(G.x, 0, (size_t)m->H * 4); layers(m, G.x, 1, 0, -1); head(m, G.x, G.normf, 1, G.logits[0]); nm5_mtl_end();
  metal_reset(m);
  fprintf(stderr, "metal: warm-up %.2f s\n", now_s() - t0);
}

// Device init + zero-copy wrap of the model map, once (shared by the vision tower and the LM forward).
int metal_wrap_once(model *m) {
  static const void *wrapped;
  if (nm5_mtl_init(getenv("NM5_METALLIB") ? getenv("NM5_METALLIB") : "metal/build/nm5.metallib")) return -1;
  if (wrapped == m->map) return 0;
  if (nm5_mtl_wrap((void *)m->map, m->map_bytes)) return -1;
  wrapped = m->map; return 0;
}

int metal_init(model *m, int ctx) {
  if (metal_wrap_once(m)) return -1;
  G.ctx = ctx; int H = m->H, NL = m->n_layers;
  G.L = calloc(NL, sizeof(mlayer)); if (!m->norm_fw) m->norm_fw = f32_copy(m->norm_f);
  G.normf = dup_f(m->norm_fw, H);
  for (int i = 0; i < NL; i++) setup_layer(m, &m->L[i], &G.L[i], ctx);
  if (m->has_mtp) {
    for (int i = 0; i < 2; i++) setup_layer(m, &m->mtp[i], &G.M[i], ctx);
    float *t;
    t = f32_copy(m->mtp_enorm); G.enorm = dup_f(t, H); free(t);
    t = f32_copy(m->mtp_hnorm); G.hnorm = dup_f(t, H); free(t);
    t = f32_copy(m->mtp_fnorm); G.fnorm = dup_f(t, H); free(t);
  }
  int IP = m->in_proj_dim, MI = m->m_inner, CD = m->conv_dim, NH = m->m_heads, E = m->n_experts, Lt = m->latent;
  int QD = m->n_heads * m->head_dim, KD = m->n_kv * m->head_dim;
  // phase 5: prefill chunks of up to pmax rows (tensor-op GEMMs + grouped MoE); per-row buffers sized for pmax
  G.pmax = getenv("NM5_PMAX") ? atoi(getenv("NM5_PMAX")) : 2048;
  if (G.pmax < TMAX || !nm5_mtl_tops_ok()) G.pmax = TMAX;
  int T = G.pmax;
  G.XW = MI > 2 * H ? MI : 2 * H;
  G.x = nm5_mtl_alloc((size_t)T * H * 4); G.xf = nm5_mtl_alloc((size_t)T * H * 4); G.x2 = nm5_mtl_alloc((size_t)T * H * 4); G.zx = nm5_mtl_alloc((size_t)T * IP * 4); G.xbc = nm5_mtl_alloc((size_t)T * CD * 4);
  G.dts = nm5_mtl_alloc((size_t)T * NH * 4); G.ys = nm5_mtl_alloc((size_t)T * MI * 4); G.logit = nm5_mtl_alloc((size_t)T * E * 4);
  G.wt = nm5_mtl_alloc(T * 64 * 4); G.idx = nm5_mtl_alloc(T * 64 * 4); G.r = nm5_mtl_alloc((size_t)T * Lt * 4);
  G.qv = nm5_mtl_alloc((size_t)T * QD * 4); G.kk = nm5_mtl_alloc((size_t)T * KD * 4); G.vv = nm5_mtl_alloc((size_t)T * KD * 4);
  for (int i = 0; i < 2; i++) G.logits[i] = nm5_mtl_alloc((size_t)T * m->vocab * 4);
  G.mlogits = nm5_mtl_alloc((size_t)T * m->vocab * 4);
  G.xh = nm5_mtl_alloc((size_t)T * G.XW * 2); G.lat = nm5_mtl_alloc((size_t)T * Lt * 2); G.lat2 = nm5_mtl_alloc((size_t)T * Lt * 2);
  G.hb = nm5_mtl_alloc((size_t)TMAX * TMAX * m->top_k * m->moe_inter * 2); G.sh = nm5_mtl_alloc((size_t)T * m->sh_inter * 2);
  G.ah = nm5_mtl_alloc((size_t)T * QD * 2);
  G.part = nm5_mtl_alloc((size_t)TMAX * m->n_heads * ((ctx + 63) / 64) * 132 * 4);
  G.mx = nm5_mtl_alloc((size_t)T * H * 4); G.mt = nm5_mtl_alloc((size_t)T * H * 4); G.mh = nm5_mtl_alloc((size_t)T * H * 4);
  for (int i = 0; i < 4; i++) G.tok[i] = nm5_mtl_alloc(T * 4);
  G.am = nm5_mtl_alloc(T * 4); G.mtok = nm5_mtl_alloc(T * 4); G.mdraft = nm5_mtl_alloc(T * 4);
  G.ck2 = -1; G.kdraft = getenv("NM5_K") ? atoi(getenv("NM5_K")) : 3;   // phase 4: 2 drafts (chained MTP) default
  G.chain = getenv("NM5_CHAIN") ? atoi(getenv("NM5_CHAIN")) : 0; G.mdraft2 = nm5_mtl_alloc(T * 4);
  if (getenv("NM5_OVL")) G.ovl = nm5_mtl_alloc((size_t)NL * 2 * 64 * 4);
  G.ovf = getenv("NM5_OVF") != NULL; G.gatef = !getenv("NM5_GATE_H"); G.munion = getenv("NM5_MOE_UNION") ? atoi(getenv("NM5_MOE_UNION")) : 3;   // phase 5: sparse union through T=3
  G.skip_conv = getenv("NM5_SKIP_CONV") != NULL; G.skip_gn = getenv("NM5_SKIP_GN") != NULL;   // timing experiments only
  G.tmax = getenv("NM5_TMAX") ? atoi(getenv("NM5_TMAX")) : 8;   // M=16 kernels measured slower than 2 x M=8 if (G.tmax < 1 || G.tmax > TMAX) G.tmax = TMAX;
  G.ok = 1;
  if (m->has_mtp) draft_q_build(m);   // ~0.15 s, at load so it is not part of the first decode
  if (!getenv("NM5_NOWARM")) warmup(m);
  fprintf(stderr, "metal: %s, model wrapped (%.1f GB)\n", nm5_mtl_device_name(), m->map_bytes / 1e9);
  return 0;
}

static void run_vars_reset(void) {   // per-request counters and decode modes
  G.gpu_ms = 0; G.ovf_max = 0; G.ovl_sum = G.ovl_n = G.ch_n = G.ch_ok = 0;
  G.d3_off = 0; G.dchk_n = G.dchk_bad = 0; G.ck2 = -1; G.mhead1 = 0;
}

void metal_reset(model *m) {
  for (int i = 0; i < m->n_layers; i++) if (m->L[i].type == L_MAMBA) {
    mlayer *g = &G.L[i];
    for (int b = 0; b < 3; b++) {
      memset(g->ssm[b], 0, (size_t)m->m_heads * m->m_head_dim * m->d_state * 4);
      memset(g->cst[b], 0, (size_t)(m->d_conv - 1) * m->conv_dim * 4);
    }
    g->cur = 0;
  }
  run_vars_reset();
}

void metal_state_save(model *m, float *ssm, float *conv) {
  size_t ssz = (size_t)m->m_heads * m->m_head_dim * m->d_state;
  size_t csz = (size_t)(m->d_conv - 1) * m->conv_dim;
  for (int i = 0; i < m->n_layers; i++) if (m->L[i].type == L_MAMBA) {
    mlayer *g = &G.L[i]; int k = m->L[i].mamba_idx;
    memcpy(ssm + (size_t)k * ssz, g->ssm[g->cur], ssz * 4);
    memcpy(conv + (size_t)k * csz, g->cst[g->cur], csz * 4);
  }
}

void metal_state_restore(model *m, const float *ssm, const float *conv) {
  size_t ssz = (size_t)m->m_heads * m->m_head_dim * m->d_state;
  size_t csz = (size_t)(m->d_conv - 1) * m->conv_dim;
  for (int i = 0; i < m->n_layers; i++) if (m->L[i].type == L_MAMBA) {
    mlayer *g = &G.L[i]; int k = m->L[i].mamba_idx;
    g->cur = 0;
    memcpy(g->ssm[0], ssm + (size_t)k * ssz, ssz * 4);
    memcpy(g->cst[0], conv + (size_t)k * csz, csz * 4);
  }
  run_vars_reset();
}

static void gemv(const tensor *t, int N, int K, int T, const uint16_t *xh, int ldx, void *y, int ldy, int flags) {
  nm5_mtl_gemv(t->fmt, t->data, N, K, t->scale, T, xh, ldx, y, ldy, flags);
}

static void ovf_scan(const uint16_t *h, size_t n) {   // debug: largest |half| (inf = overflow)
  for (size_t i = 0; i < n; i++) {
    uint16_t b = h[i] & 0x7fff; float v;
    if (b >= 0x7c00) v = INFINITY; else { _Float16 f; memcpy(&f, &b, 2); v = (float)f; }
    if (v > G.ovf_max) G.ovf_max = v;
  }
}

// One block on T rows of x (row stride H). pos: first row's position (attention). ck: mamba checkpoint row
// (state after row ck stays in the current buffer, final state goes to the other buffer) or -1 (in place).
static void blk(model *m, layer *l, mlayer *g, float *x, int T, int pos, int ck) {
  int H = m->H, XW = G.XW;
  nm5_mtl_rmsnorm_rows(x, H, g->normw, G.xh, XW, H, T, m->eps, 0);
  if (l->type == L_MAMBA) {
    int IP = m->in_proj_dim, MI = m->m_inner, CD = m->conv_dim, NH = m->m_heads;
    // ck >= 0: state after row ck stays in buffer cur; with G.ck2 >= 0 the state after row ck2 goes to cur+1
    // and the final state to cur+2, else the final state to cur+1 (mod 3). Accepting a drafts = advance by a.
    int ck2 = ck >= 0 ? G.ck2 : -1, a = g->cur, c2 = (a + 1) % 3, b = ck < 0 ? a : ck2 >= 0 ? (a + 2) % 3 : c2;
    gemv(l->in_proj, IP, H, T, G.xh, XW, G.zx, IP, 0);
    if (!G.skip_conv) nm5_mtl_mamba_conv_rows(G.zx, IP, g->cst[a], g->cst[b], ck >= 0 ? g->cst[a] : NULL, ck,
                            ck2 >= 0 ? g->cst[c2] : NULL, ck2, g->convw, g->convb, G.xbc, g->dtb, G.dts, MI, CD, NH, T);
    nm5_mtl_mamba_ssm_rows(g->ssm[a], g->ssm[b], ck >= 0 ? g->ssm[a] : NULL, ck, ck2 >= 0 ? g->ssm[c2] : NULL, ck2, G.xbc, G.dts, g->A, g->D,
                           G.zx, IP, G.ys, NH, m->m_head_dim, m->m_groups, CD, T);
    if (!G.skip_gn) nm5_mtl_group_rmsnorm_rows(G.ys, g->gnw, G.xh, MI, MI / m->m_groups, T, m->eps);
    gemv(l->out_proj, H, MI, T, G.xh, MI, x, H, NM5_ACCUM);
  } else if (l->type == L_ATTN) {
    int nq = m->n_heads, nkv = m->n_kv, hd = m->head_dim;
    gemv(l->q, nq * hd, H, T, G.xh, XW, G.qv, nq * hd, 0);
    gemv(l->k, nkv * hd, H, T, G.xh, XW, G.kk, nkv * hd, 0);
    gemv(l->v, nkv * hd, H, T, G.xh, XW, G.vv, nkv * hd, 0);
    nm5_mtl_kv_append_rows(G.kk, G.vv, g->Kc, g->Vc, nkv, pos, T, G.ctx);
    if (!(T > TMAX && !getenv("NM5_PF_OLD") && nm5_mtl_attn_prefill(G.qv, g->Kc, g->Vc, G.ah, nq, nkv, pos, T, G.ctx)))   // phase 6: one tensor-op dispatch
    for (int r0 = 0; r0 < T; r0 += TMAX)   // part scratch holds TMAX rows
      nm5_mtl_attn_rows(G.qv + (size_t)r0 * nq * hd, g->Kc, g->Vc, G.ah + (size_t)r0 * nq * hd, nq, nkv, pos + r0 + 1,
                        T - r0 < TMAX ? T - r0 : TMAX, G.ctx, G.part);
    if (getenv("NM5_PFCHK") && T > TMAX) {   // debug: tensor-op prefill attention vs per-row reference, max |diff| per layer
      static uint16_t *ref; static size_t rc; size_t n = (size_t)T * nq * hd;
      if (n > rc) { rc = n; ref = nm5_mtl_alloc(n * 2); }
      for (int r0 = 0; r0 < T; r0 += TMAX)
        nm5_mtl_attn_rows(G.qv + (size_t)r0 * nq * hd, g->Kc, g->Vc, ref + (size_t)r0 * nq * hd, nq, nkv, pos + r0 + 1,
                          T - r0 < TMAX ? T - r0 : TMAX, G.ctx, G.part);
      nm5_mtl_end();
      float md = 0; int mr = -1, mh = -1;
      for (size_t i = 0; i < n; i++) { float d = fabsf((float)((const __fp16 *)G.ah)[i] - (float)((const __fp16 *)ref)[i]); if (d > md || d != d) { md = d; mr = i / (nq * hd); mh = i / hd % nq; } }
      fprintf(stderr, "pfchk pos %d T %d maxdiff %g row %d head %d\n", pos, T, md, mr, mh);
      nm5_mtl_begin();
    }
    gemv(l->o, H, nq * hd, T, G.ah, nq * hd, x, H, NM5_ACCUM);
  } else {   // latent MoE, wave order (G): gate | fc1 | shared-up, then router | shared-down, routed, fc2
    int E = m->n_experts, K = m->top_k, I = m->moe_inter, Lt = m->latent, SI = m->sh_inter;
    // NM5_OVL=1: keep every main layer's routing (rows x 64) for the expert-overlap measurement
    uint32_t *IDX = G.ovl && g >= G.L && g < G.L + m->n_layers ? G.ovl + (size_t)(g - G.L) * 2 * 64 : G.idx;
    if (l->gate->fmt == F_BF16 && G.gatef) {   // router in fp32 activations (expert choice is discrete)
      nm5_mtl_rmsnorm_rows(x, H, g->normw, G.xf, H, H, T, m->eps, 1);
      nm5_mtl_bf16_xf(l->gate->data, E, H, l->gate->scale, T, G.xf, H, G.logit, E, 0);
    } else gemv(l->gate, E, H, T, G.xh, XW, G.logit, E, 0);
    gemv(l->fc1, Lt, H, T, G.xh, XW, G.lat, Lt, NM5_HALF_OUT);
    gemv(l->sh_up, SI, H, T, G.xh, XW, G.sh, SI, NM5_RELU2 | NM5_HALF_OUT);
    int grouped = T > TMAX && IDX == G.idx;   // prefill chunk: batched router + grouped experts (tops.metal)
    if (grouped) nm5_mtl_router_rows(G.logit, g->gb, IDX, G.wt, E, K, m->routed_scale, m->norm_topk, T);
    else for (int t = 0; t < T; t++)
      nm5_mtl_router(G.logit + (size_t)t * E, g->gb, IDX + t * 64, G.wt + t * 64, E, K, m->routed_scale, m->norm_topk);
    gemv(l->sh_down, H, SI, T, G.sh, SI, x, H, NM5_ACCUM);
    if (grouped) nm5_mtl_moe_grouped(g->ebase, g->espan, g->tab, g->gs, E, IDX, G.wt, K, I, Lt, T, G.lat, G.r);
    else if (T > 1 && T <= G.munion)   // union kernel only pays at T=2 (M=8 union measured 95 ms/chunk vs 61 per row)
      nm5_mtl_moe_rows(g->ebase, g->espan, g->tab, g->gs, E, IDX, G.wt, K, I, Lt, T, G.lat, G.hb, G.r, 0);
    else for (int t = 0; t < T; t++)
      nm5_mtl_moe_gpu(g->ebase, g->espan, g->tab, g->gs, E, IDX + t * 64, G.wt + t * 64, K, I, Lt,
                      G.lat + (size_t)t * Lt, G.hb + (size_t)t * K * I, G.r + (size_t)t * Lt, 0);
    nm5_mtl_f32_to_h(G.r, G.lat2, T * Lt);
    gemv(l->fc2, H, Lt, T, G.lat2, Lt, x, H, NM5_ACCUM);
    if (G.ovf) {   // NM5_OVF=1: check the fp16 relu2 activations (shared + routed hidden) on real data
      nm5_mtl_end(); ovf_scan(G.sh, (size_t)T * SI); ovf_scan(G.hb, (size_t)T * (T > 1 && T <= G.munion ? (T <= 2 ? 2 : T <= 4 ? 4 : T <= 8 ? 8 : 16) : 1) * K * I); nm5_mtl_begin();
    }
  }
}

// NM5_PPROF=1: prefill profile, one command buffer per layer; GPU ms summed per layer type, printed at exit.
static double pprof_ms[4], pp_rows, pp_tiles, pp_max, pp_nz, pp_n; static int pprof_n[4], pprof_on = -1;
static void pprof_print(void) { const char *nm[4] = {"mamba", "moe", "attn", "?"};
  for (int i = 0; i < 3; i++) fprintf(stderr, "pprof %-5s %4d layers %9.1f ms\n", nm[i], pprof_n[i], pprof_ms[i]);
  if (pp_n) fprintf(stderr, "pprof experts: mean active %.1f, mean max rows %.1f, 64-row tile fill %.3f\n", pp_nz / pp_n, pp_max / pp_n, pp_rows / pp_tiles); }
static void pprof_experts(int E, int T) {
  const uint32_t *c = nm5_mtl_moe_counts(); if (!c || T <= 8) return;
  for (int e = 0; e < E; e++) { pp_rows += c[e]; pp_tiles += (c[e] + 63) / 64 * 64; if (c[e]) pp_nz++; }
  uint32_t mx = 0; for (int e = 0; e < E; e++) if (c[e] > mx) mx = c[e]; pp_max += mx; pp_n++; }

// ---- MTP draft head shortlist: NVFP4 (t16x64) copy of the fp8 lm_head, built once at first spec use ----
#include <dispatch/dispatch.h>
static float e4m3_val(uint8_t b) {
  int e = (b >> 3) & 15, mt = b & 7; float v = e ? ldexpf(1.0f + mt / 8.0f, e - 7) : ldexpf(mt / 8.0f, -6);
  return (b & 0x80) ? -v : v;
}
static float e4tab[127];   // positive finite e4m3 values for codes 0..126 (increasing)
static uint8_t e4m3_enc(float v) {   // nearest positive code
  int lo = 0, hi = 126;
  while (hi - lo > 1) { int mid = (lo + hi) / 2; if (e4tab[mid] <= v) lo = mid; else hi = mid; }
  return (uint8_t)(v - e4tab[lo] <= e4tab[hi] - v ? lo : hi);
}
static const float fp4v[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
static uint8_t fp4_enc(float x) {
  float a = fabsf(x); int c = 0; float bd = 1e30f;
  for (int i = 0; i < 8; i++) { float d = fabsf(a - fp4v[i]); if (d < bd) { bd = d; c = i; } }
  return (uint8_t)(c | (x < 0 && c ? 8 : 0));
}
typedef struct { const uint8_t *w; uint8_t *q; int K; float g2; float lut[256]; } dqjob;
static void dq_rowblock(void *ctx, size_t rb) {   // 16 rows x K -> K/64 tiles of 576 B
  dqjob *j = ctx; int K = j->K, kt = K / 64;
  for (int t = 0; t < kt; t++) {
    uint8_t *tile = j->q + ((size_t)rb * kt + t) * 576;
    memset(tile, 0, 576);
    for (int r = 0; r < 16; r++) {
      const uint8_t *src = j->w + ((size_t)rb * 16 + r) * K + t * 64;
      for (int g = 0; g < 4; g++) {
        float v[16], amax = 0;
        for (int i = 0; i < 16; i++) { v[i] = j->lut[src[g * 16 + i]]; if (fabsf(v[i]) > amax) amax = fabsf(v[i]); }
        uint8_t sc = e4m3_enc(amax / 6.0f / j->g2); float s = e4tab[sc] * j->g2;
        tile[512 + r * 4 + g] = sc;
        for (int i = 0; i < 16; i++) {
          int kk = g * 16 + i; uint8_t c = s > 0 ? fp4_enc(v[i] / s) : 0;
          tile[r * 32 + kk / 2] |= (uint8_t)(c << ((kk & 1) * 4));
        }
      }
    }
  }
}
static void draft_q_build(model *m) {
  if (G.dq || m->lm_head->fmt != F_FP8 || (getenv("NM5_DRAFT_Q") && !atoi(getenv("NM5_DRAFT_Q")))) return;
  double t0 = now_s(); int V = m->vocab, K = m->H;
  static dqjob j; j.w = m->lm_head->data; j.K = K;
  for (int c = 0; c < 127; c++) e4tab[c] = e4m3_val((uint8_t)c);
  float amax = 0;
  for (int b = 0; b < 256; b++) { j.lut[b] = (b & 0x7f) == 0x7f ? 0 : e4m3_val((uint8_t)b); if (fabsf(j.lut[b]) > amax) amax = fabsf(j.lut[b]); }
  j.g2 = amax / 6.0f / 448.0f;
  G.dq = nm5_mtl_alloc((size_t)V * K / 2 * 9 / 8); j.q = G.dq;
  dispatch_apply_f(V / 16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, dq_rowblock);
  G.dqs = j.g2 * m->lm_head->scale; G.dq_on = 1;
  G.dchk = getenv("NM5_DRAFT_CHECK") != NULL; if (G.dchk) G.mchk = nm5_mtl_alloc(64 * 4);
  fprintf(stderr, "metal: draft head shortlist (NVFP4 lm_head copy %.2f GB) built in %.2f s\n", (double)V * K / 2 * 9 / 8 / 1e9, now_s() - t0);
}

static void layers(model *m, float *x, int T, int pos, int ck) {
  if (pprof_on < 0) { pprof_on = getenv("NM5_PPROF") != NULL; if (pprof_on) atexit(pprof_print); }
  for (int i = 0; i < m->n_layers; i++) {
    blk(m, &m->L[i], &G.L[i], x, T, pos, ck);
    if (pprof_on && T > 1) { nm5_mtl_end(); int ty = m->L[i].type; if (ty > 2) ty = 3; pprof_ms[ty] += nm5_mtl_last_gpu_ms(); pprof_n[ty]++; if (ty == L_MOE) pprof_experts(m->n_experts, T); nm5_mtl_begin(); }
  }
}
static void head(model *m, const float *x, const float *nw, int rows, float *logits) {
  nm5_mtl_rmsnorm_rows(x, m->H, nw, G.xh, G.XW, m->H, rows, m->eps, 0);
  gemv(m->lm_head, m->vocab, m->H, rows, G.xh, G.XW, logits, m->vocab, 0);
}
static void adv_mamba(model *m, int k) {
  for (int i = 0; i < m->n_layers; i++) if (m->L[i].type == L_MAMBA) G.L[i].cur = (G.L[i].cur + k) % 3;
}
static void flip_mamba(model *m) { adv_mamba(m, 1); }
static void unflip_mamba(model *m) { adv_mamba(m, 2); }

// MTP head on GPU: rows (hid[t] pre-norm_f, tok[t]) -> mdraft[t] = argmax logits. Own KV at mpos.
static void mtp_rows_x(model *m, const float *hid, const float *hidnorm, const uint32_t *tok, int T, int mpos, uint32_t *draft) {
  int H = m->H, XW = G.XW;
  if (hidnorm) nm5_mtl_rmsnorm_rows(hid, H, hidnorm, G.mt, H, H, T, m->eps, 1);   // before embed: hid may be G.mx
  nm5_mtl_embed(m->embed->data, m->embed->nbytes, tok, G.mx, H, T);
  nm5_mtl_rmsnorm_rows(G.mx, H, G.enorm, G.xh, XW, H, T, m->eps, 0);
  nm5_mtl_rmsnorm_rows(hidnorm ? G.mt : hid, H, G.hnorm, G.xh + H, XW, H, T, m->eps, 0);
  gemv(m->mtp_eh, H, 2 * H, T, G.xh, XW, G.mx, H, 0);
  for (int i = 0; i < 2; i++) blk(m, &m->mtp[i], &G.M[i], G.mx, T, mpos, -1);
  const float *hx = G.mhead1 ? G.mx + (size_t)(T - 1) * H : G.mx; int hr = G.mhead1 ? 1 : T;   // prompt pass: last row only
  if (G.dq_on) {
    nm5_mtl_rmsnorm_rows(hx, H, G.fnorm, G.xh, XW, H, hr, m->eps, 0);
    nm5_mtl_draft_head(G.dq, G.dqs, m->lm_head->data, m->lm_head->scale, m->vocab, H, hr, G.xh, XW, G.mlogits, draft);
    if (G.dchk) {   // NM5_DRAFT_CHECK=1: full head too, compared after the step (draft_check)
      gemv(m->lm_head, m->vocab, H, hr, G.xh, XW, G.mlogits, m->vocab, 0);
      nm5_mtl_argmax(G.mlogits, G.mchk + (draft == G.mdraft2 ? 32 : 0), m->vocab, hr);
    }
  } else { head(m, hx, G.fnorm, hr, G.mlogits); nm5_mtl_argmax(G.mlogits, draft, m->vocab, hr); }
}
static void mtp_rows(model *m, const float *hid, const uint32_t *tok, int T, int mpos) { mtp_rows_x(m, hid, G.normf, tok, T, mpos, G.mdraft); }
// MTP over the prompt (or uncached suffix): pairs (h_t, tok_{t+1}) fill the MTP KV cache; returns the first draft.
// Prefill-size chunks (grouped experts), lm_head on the last row of each chunk only.
static int mtp_prompt(model *m, state *s, const int *ids, const float *prev_hid, const float *phid, int cached, int T, int y) {
  int H = m->H, nmtp = cached > 0 ? (T - cached + 1) : T, cs = nmtp > TMAX ? G.pmax : TMAX;
  int mpos = cached > 0 ? cached - 1 : 0;
  for (int c0 = 0; c0 < nmtp; c0 += cs) {
    int k = nmtp - c0 < cs ? nmtp - c0 : cs;
    if (cached > 0 && c0 == 0) {
      memcpy(G.mh, prev_hid, (size_t)H * 4);
      if (k > 1) memcpy(G.mh + H, phid, (size_t)(k - 1) * H * 4);
    } else {
      int off = c0 - (cached > 0 ? 1 : 0);
      memcpy(G.mh, phid + (size_t)off * H, (size_t)k * H * 4);
    }
    for (int t = 0; t < k; t++) {
      int p = mpos + t;
      G.mtok[t] = (uint32_t)(p + 1 < T ? ids[p + 1] : y);
    }
    nm5_mtl_begin(); G.mhead1 = 1; mtp_rows(m, G.mh, G.mtok, k, mpos); G.mhead1 = 0; nm5_mtl_end();
    mpos += k;
  }
  s->mpos = mpos;
  return (int)G.mdraft[0];
}
// NM5_CHAIN=1|2 (measurement): second MTP pass on the accept-path draft (row 1), hidden = MTP block output of
// that row normed by norm_f (1) or by the MTP final_layernorm (2). Writes KV at mpos+2 (overwritten next step).
static void mtp_chain(model *m, int mpos) {
  if (!G.chain) return;
  nm5_mtl_rmsnorm_rows(G.mx + m->H, m->H, G.chain == 1 ? G.normf : G.fnorm, G.mh, m->H, m->H, 1, m->eps, 1);
  mtp_rows_x(m, G.mh, NULL, G.mdraft + 1, 1, mpos + 2, G.mdraft2);
}


// NM5_PROFILE=1: GPU time of the pieces of a decode step (clobbers state; timing only).
static void profile(model *m) {
  const char *nm[] = {"layers T=1", "layers T=2 ck", "layers T=4", "layers T=8", "head T=1", "head T=2", "mtp T=1", "mtp T=2", "mamba T=1", "mamba T=2", "moe T=1", "moe T=2", "attn T=1", "attn T=2",
                      "op m.in_proj", "op m.out_proj", "op m.norm+conv+ssm+gn", "op e.router-in+fc1+shup", "op e.route+routed", "op e.shdown+fc2", "op attn blk",
                      "op gate(xf)", "op fc1", "op sh_up", "op sh_down", "op fc2", "op router", "op routed"};
  int c0 = getenv("NM5_PC") ? atoi(getenv("NM5_PC")) : 0;
  for (int c = c0; c < 28; c++) {
    double best = 1e9;
    for (int r = 0; r < 5; r++) {
      nm5_mtl_begin();
      switch (c) {
        case 0: layers(m, G.x, 1, 10, -1); break;
        case 1: layers(m, G.x, 2, 10, 0); break;
        case 2: layers(m, G.x, 4, 10, -1); break;
        case 3: layers(m, G.x, getenv("NM5_PT") ? atoi(getenv("NM5_PT")) : 8, 10, -1); break;
        case 4: head(m, G.x, G.normf, 1, G.logits[0]); break;
        case 5: head(m, G.x, G.normf, 2, G.logits[0]); break;
        case 6: mtp_rows(m, G.x, G.am, 1, 10); break;
        case 7: mtp_rows(m, G.x, G.am, 2, 10); break;
        case 14: case 15: case 16: case 17: case 18: case 19: case 20: {   // per-op, every layer of its type, T=1
          int H = m->H, XW = G.XW;
          for (int i = 0; i < m->n_layers; i++) {
            layer *l = &m->L[i]; mlayer *g = &G.L[i];
            if (c <= 16 && l->type != L_MAMBA) continue;
            if (c >= 17 && c <= 19 && l->type != L_MOE) continue;
            if (c == 20 && l->type != L_ATTN) continue;
            if (c == 14) gemv(l->in_proj, m->in_proj_dim, H, 1, G.xh, XW, G.zx, m->in_proj_dim, 0);
            if (c == 15) gemv(l->out_proj, H, m->m_inner, 1, G.xh, m->m_inner, G.x, H, NM5_ACCUM);
            if (c == 16) {
              nm5_mtl_rmsnorm_rows(G.x, H, g->normw, G.xh, XW, H, 1, m->eps, 0);
              nm5_mtl_mamba_conv_rows(G.zx, m->in_proj_dim, g->cst[0], g->cst[0], NULL, -1, NULL, -1, g->convw, g->convb, G.xbc, g->dtb, G.dts, m->m_inner, m->conv_dim, m->m_heads, 1);
              nm5_mtl_mamba_ssm_rows(g->ssm[0], g->ssm[0], NULL, -1, NULL, -1, G.xbc, G.dts, g->A, g->D, G.zx, m->in_proj_dim, G.ys, m->m_heads, m->m_head_dim, m->m_groups, m->conv_dim, 1);
              nm5_mtl_group_rmsnorm_rows(G.ys, g->gnw, G.xh, m->m_inner, m->m_inner / m->m_groups, 1, m->eps);
            }
            if (c == 17) {
              nm5_mtl_rmsnorm_rows(G.x, H, g->normw, G.xf, H, H, 1, m->eps, 1);
              nm5_mtl_bf16_xf(l->gate->data, m->n_experts, H, l->gate->scale, 1, G.xf, H, G.logit, m->n_experts, 0);
              gemv(l->fc1, m->latent, H, 1, G.xh, XW, G.lat, m->latent, NM5_HALF_OUT);
              gemv(l->sh_up, m->sh_inter, H, 1, G.xh, XW, G.sh, m->sh_inter, NM5_RELU2 | NM5_HALF_OUT);
            }
            if (c == 18) {
              nm5_mtl_router(G.logit, g->gb, G.idx, G.wt, m->n_experts, m->top_k, m->routed_scale, m->norm_topk);
              nm5_mtl_moe_gpu(g->ebase, g->espan, g->tab, g->gs, m->n_experts, G.idx, G.wt, m->top_k, m->moe_inter, m->latent, G.lat, G.hb, G.r, 0);
            }
            if (c == 19) {
              gemv(l->sh_down, H, m->sh_inter, 1, G.sh, m->sh_inter, G.x, H, NM5_ACCUM);
              nm5_mtl_f32_to_h(G.r, G.lat2, m->latent);
              gemv(l->fc2, H, m->latent, 1, G.lat2, m->latent, G.x, H, NM5_ACCUM);
            }
            if (c == 20) blk(m, l, g, G.x, 1, 10, -1);
          }
          break;
        }
        case 21: case 22: case 23: case 24: case 25: case 26: case 27: {   // single MoE ops x40, T = NM5_PT2 (default 1)
          int H = m->H, XW = G.XW, T = getenv("NM5_PT2") ? atoi(getenv("NM5_PT2")) : 1, E = m->n_experts, Lt = m->latent;
          for (int i = 0; i < m->n_layers; i++) {
            layer *l = &m->L[i]; mlayer *g = &G.L[i];
            if (l->type != L_MOE) continue;
            if (c == 21) nm5_mtl_bf16_xf(l->gate->data, E, H, l->gate->scale, T, G.xf, H, G.logit, E, 0);
            if (c == 22) gemv(l->fc1, Lt, H, T, G.xh, XW, G.lat, Lt, NM5_HALF_OUT);
            if (c == 23) gemv(l->sh_up, m->sh_inter, H, T, G.xh, XW, G.sh, m->sh_inter, NM5_RELU2 | NM5_HALF_OUT);
            if (c == 24) gemv(l->sh_down, H, m->sh_inter, T, G.sh, m->sh_inter, G.x, H, NM5_ACCUM);
            if (c == 25) gemv(l->fc2, H, Lt, T, G.lat2, Lt, G.x, H, NM5_ACCUM);
            if (c == 26) for (int t = 0; t < T; t++) nm5_mtl_router(G.logit + (size_t)t * E, g->gb, G.idx + t * 64, G.wt + t * 64, E, m->top_k, m->routed_scale, m->norm_topk);
            if (c == 27) {   // synthetic routing: rows share the first NM5_SHARE (default 8 = measured 35%) experts
              int sh = getenv("NM5_SHARE") ? atoi(getenv("NM5_SHARE")) : 8;
              uint32_t *IX = G.idx + i * 256; float *WT = G.wt + i * 256;   // per layer: one command buffer
              for (int t = 0; t < T; t++) for (int j = 0; j < m->top_k; j++) {
                IX[t * 64 + j] = j < sh ? (uint32_t)(j * 19 + i) % E : (uint32_t)(j * 19 + i + 211 * (t + 1)) % E;
                WT[t * 64 + j] = 1.0f / m->top_k;
              }
              if (T == 1) nm5_mtl_moe_gpu(g->ebase, g->espan, g->tab, g->gs, E, IX, WT, m->top_k, m->moe_inter, Lt, G.lat, G.hb, G.r, 0);
              else if (getenv("NM5_PERROW")) for (int t = 0; t < T; t++)
                nm5_mtl_moe_gpu(g->ebase, g->espan, g->tab, g->gs, E, IX + t * 64, WT + t * 64, m->top_k, m->moe_inter, Lt,
                                G.lat + (size_t)t * Lt, G.hb + (size_t)t * m->top_k * m->moe_inter, G.r + (size_t)t * Lt, 0);
              else nm5_mtl_moe_rows(g->ebase, g->espan, g->tab, g->gs, E, IX, WT, m->top_k, m->moe_inter, Lt, T, G.lat, G.hb, G.r, 0);
            }
          }
          break;
        }
        default: {
          int T = (c & 1) ? (getenv("NM5_PT2") ? atoi(getenv("NM5_PT2")) : 2) : 1, ty = (c - 8) / 2;
          for (int i = 0; i < m->n_layers; i++) if (m->L[i].type == ty) blk(m, &m->L[i], &G.L[i], G.x, T, 10, T == 2 ? 0 : -1);
        }
      }
      nm5_mtl_end(); double t = nm5_mtl_last_gpu_ms(); if (t < best) best = t;
    }
    int d, b; nm5_mtl_stats(&d, &b);
    fprintf(stderr, "profile %-14s %7.3f ms\n", nm[c], best);
  }
}

// Host-embedding forward (prefill, eval): T rows in chunks of TMAX, one command buffer per chunk.
void metal_forward(model *m, const float *x, int T, int pos, float *hid, float *logits, int nlogits) {
  int H = m->H, V = m->vocab, cs = T > TMAX ? G.pmax : G.tmax, nc = (T + cs - 1) / cs;
  void *h[2] = {0};
  float *xs[2] = {G.x, G.x2};
  for (int c = 0; c <= nc; c++) {
    if (c < nc) {   // encode + commit chunk c while chunk c-1 runs
      int c0 = c * cs, n = T - c0 < cs ? T - c0 : cs;
      float *xb = xs[c & 1];
      memcpy(xb, x + (size_t)c0 * H, (size_t)n * H * 4);
      nm5_mtl_begin();
      layers(m, xb, n, pos + c0, -1);
      int g0 = T - nlogits > c0 ? T - nlogits : c0, lo = g0 - c0, cnt = n - lo;
      if (logits && nlogits > 0 && cnt > 0) head(m, xb + (size_t)lo * H, G.normf, cnt, G.logits[c & 1]);
      h[c & 1] = nm5_mtl_commit();
    }
    if (c > 0) {   // finish chunk c-1
      int p = c - 1, c0 = p * cs, n = T - c0 < cs ? T - c0 : cs;
      nm5_mtl_wait(h[p & 1]); h[p & 1] = NULL;
      if (getenv("NM5_DBG")) fprintf(stderr, "chunk %d gpu %.2f ms t=%.3f\n", p, nm5_mtl_last_gpu_ms(), now_s());
      int g0 = T - nlogits > c0 ? T - nlogits : c0, cnt = n - (g0 - c0);
      if (hid) memcpy(hid + (size_t)c0 * H, xs[p & 1], (size_t)n * H * 4);
      if (logits && nlogits > 0 && cnt > 0) memcpy(logits + (size_t)(g0 - (T - nlogits)) * V, G.logits[p & 1], (size_t)cnt * V * 4);
    }
  }
  if (G.ovf) fprintf(stderr, "metal: max |fp16 relu2 activation| = %g (fp16 max 65504)\n", G.ovf_max);
}

// Greedy decode, pipelined: step i reads tok[i&3], writes tok[(i+1)&3] (GPU argmax) and logits[i&1].
// Step i+1 is encoded and committed before step i is waited on.
static int decode_greedy(model *m, state *s, int y, int n, int eos, int *out, int ng, double *calls,
                         void (*on_logits)(const float *, int, void *), void *ud) {
  int H = m->H, V = m->vocab, pos = s->pos;
  void *h[2] = {0}; int enc = 0;
  G.tok[0][0] = y;
  int need = n - ng;   // forwards still needed (each yields one token)
  if (need <= 0 || y == eos) return ng;
  for (; enc < 2 && enc < need; enc++) {
    nm5_mtl_begin();
    nm5_mtl_embed(m->embed->data, m->embed->nbytes, G.tok[enc & 3], G.x, H, 1);
    layers(m, G.x, 1, pos + enc, -1);
    head(m, G.x, G.normf, 1, G.logits[enc & 1]);
    nm5_mtl_argmax(G.logits[enc & 1], G.tok[(enc + 1) & 3], V, 1);
    h[enc & 1] = nm5_mtl_commit();
  }
  for (int i = 0; i < need; i++) {
    if (getenv("NM5_DBG")) fprintf(stderr, "wait i=%d h=%p enc=%d need=%d\n", i, h[i & 1], enc, need);
    nm5_mtl_wait(h[i & 1]); h[i & 1] = NULL; (*calls)++; G.gpu_ms += nm5_mtl_last_gpu_ms();
    int t = (int)G.tok[(i + 1) & 3][0];
    out[ng++] = t; if (on_logits) on_logits(G.logits[i & 1], V, ud);
    if (t == eos) break;
    if (enc < need) {   // logits[i&1] consumed: step enc (= i+2) may now be encoded
      nm5_mtl_begin();
      nm5_mtl_embed(m->embed->data, m->embed->nbytes, G.tok[enc & 3], G.x, H, 1);
      layers(m, G.x, 1, pos + enc, -1);
      head(m, G.x, G.normf, 1, G.logits[enc & 1]);
      nm5_mtl_argmax(G.logits[enc & 1], G.tok[(enc + 1) & 3], V, 1);
      h[enc & 1] = nm5_mtl_commit(); enc++;
    }
  }
  for (int i = 0; i < 2; i++) if (h[i]) nm5_mtl_wait(h[i]);
  s->pos = pos + enc;
  return ng;
}

// MTP speculative decode (greedy): verify [y, d] as one T=2 forward, then the MTP head on both rows
// (row 0 serves the reject case, rows 0..1 the accept case), all in one command buffer.
static int decode_spec(model *m, state *s, const int *ids, const float *prev_hid, const float *phid, int cached, int T, int y, int n, int eos,
                       int *out, int ng, double *calls, double *acc,
                       void (*on_logits)(const float *, int, void *), void *ud) {
  int H = m->H, V = m->vocab, pos = s->pos, mpos = T;
  // MTP over the prompt (or uncached suffix + crossing pair): pairs (h_t, tok_{t+1}), t < T
  int d0 = mtp_prompt(m, s, ids, prev_hid, phid, cached, T, y);
  if (ng >= n || y == eos) { s->pos = pos; s->mpos = mpos; return ng; }
  int d = d0, prev_c = -1;
  // Step s+1 is encoded (assuming accept: pos+2, mamba buffers flipped) while step s runs; on reject it
  // is dropped and re-encoded. Execution never overlaps: s+1 is committed after s's tokens are read.
  #define ENC(P, MP) (nm5_mtl_begin(), nm5_mtl_embed(m->embed->data, m->embed->nbytes, G.tok[0], G.x, H, 2), \
    layers(m, G.x, 2, (P), 0), head(m, G.x, G.normf, 2, G.logits[0]), nm5_mtl_argmax(G.logits[0], G.am, V, 2), \
    mtp_rows(m, G.x, G.am, 2, (MP)), mtp_chain(m, (MP)), nm5_mtl_close())
  G.tok[0][0] = y; G.tok[0][1] = d;
  void *h = ENC(pos, mpos); nm5_mtl_submit(h);
  while (1) {
    void *hn = NULL;
    if (ng + 2 < n) { flip_mamba(m); hn = ENC(pos + 2, mpos + 2); }
    nm5_mtl_wait(h); (*calls)++; G.gpu_ms += nm5_mtl_last_gpu_ms();
    if (G.ovl) for (int i = 0; i < m->n_layers; i++) if (m->L[i].type == L_MOE) {
      const uint32_t *a = G.ovl + (size_t)i * 128, *b = a + 64; int c = 0;
      for (int u = 0; u < m->top_k; u++) for (int v = 0; v < m->top_k; v++) c += a[u] == b[v];
      G.ovl_sum += c; G.ovl_n++;
    }
    int t1 = (int)G.am[0], acc_ = 0;
    if (G.chain && prev_c >= 0 && t1 == d) { G.ch_n++; G.ch_ok += (int)G.am[1] == prev_c; }
    out[ng++] = t1; if (on_logits) on_logits(G.logits[0], V, ud);
    if (t1 == d && ng < n && t1 != eos) {
      (*acc)++; acc_ = 1;
      int t2 = (int)G.am[1];
      out[ng++] = t2; if (on_logits) on_logits(G.logits[0] + V, V, ud);
      pos += 2; mpos += 2; y = t2; d = (int)G.mdraft[1]; prev_c = G.chain ? (int)G.mdraft2[0] : -1;
      if (!hn) flip_mamba(m);
    } else { pos += 1; mpos += 1; y = t1; d = (int)G.mdraft[0]; prev_c = -1; }
    if (ng >= n || y == eos) { if (hn) { nm5_mtl_drop(hn); if (!acc_) unflip_mamba(m); } break; }
    G.tok[0][0] = y; G.tok[0][1] = d;
    if (acc_ && hn) h = hn;
    else {
      if (hn) { nm5_mtl_drop(hn); unflip_mamba(m); }
      h = ENC(pos, mpos);
    }
    nm5_mtl_submit(h);
  }
  #undef ENC
  s->pos = pos; s->mpos = mpos;
  return ng;
}

// Chained MTP draft from MTP row r (its block output, normed by the MTP final_layernorm): mdraft2[0] is the
// guess for the token after mdraft[r]. KV at mpos+r+1 lies beyond the real rows and is overwritten later.
static void mtp_chain_row(model *m, int r, int mpos) {
  nm5_mtl_rmsnorm_rows(G.mx + (size_t)r * m->H, m->H, G.fnorm, G.mh, m->H, m->H, 1, m->eps, 1);
  mtp_rows_x(m, G.mh, NULL, G.mdraft + r, 1, mpos + r + 1, G.mdraft2);
}

// MTP speculative decode with up to 2 drafts per step (NM5_K=3): drafts [d1, d2] where d2 comes from chaining
// the MTP head on its own output (92% conditional acceptance measured). Verify T = 1 + drafts rows in one
// forward; Mamba state after rows 0 / 1 / 2 kept in 3 buffers. A step with 2 drafts exists only after a step
// whose drafts were all accepted (the chain is computed on the last row only).
static int decode_spec3(model *m, state *s, const int *ids, const float *prev_hid, const float *phid, int cached, int T, int y, int n, int eos,
                        int *out, int ng, double *calls, double *acc,
                        void (*on_logits)(const float *, int, void *), void *ud) {
  int H = m->H, V = m->vocab, pos = s->pos, mpos = T;
  int d0 = mtp_prompt(m, s, ids, prev_hid, phid, cached, T, y);
  if (ng >= n || y == eos) { s->pos = pos; s->mpos = mpos; return ng; }
  int d1 = d0, d2 = -1, R = 2;   // R = rows of the current step
  // Adaptive depth: the 2nd (chained) draft pays only while it is accepted often enough (T=3 step ~36 ms vs
  // T=2 ~29 ms: break-even near 45%). After NM5_Q3W (16) T=3 steps whose 1st draft was accepted, if the 2nd
  // was accepted in < NM5_Q3 (0.45) of them, run 1-draft steps (no chain pass) for 4*W steps, then probe again.
  int use3 = 1, q3w = getenv("NM5_Q3W") ? atoi(getenv("NM5_Q3W")) : 16, q3n = 0, q3a = 0, off = 0, hn_rr = 0, chained = 1;
  double q3t = getenv("NM5_Q3") ? atof(getenv("NM5_Q3")) : 0.45;
  #define ENC3(P, MP, RR) (nm5_mtl_begin(), G.ck2 = (RR) == 3 ? 1 : -1, \
    nm5_mtl_embed(m->embed->data, m->embed->nbytes, G.tok[0], G.x, H, (RR)), layers(m, G.x, (RR), (P), 0), G.ck2 = -1, \
    head(m, G.x, G.normf, (RR), G.logits[0]), nm5_mtl_argmax(G.logits[0], G.am, V, (RR)), \
    mtp_rows(m, G.x, G.am, (RR), (MP)), (use3 ? mtp_chain_row(m, (RR) - 1, (MP)) : (void)0), nm5_mtl_close())
  G.tok[0][0] = y; G.tok[0][1] = d1;
  // Fallback to plain greedy when drafts stop being accepted (repetitive/degenerate text: a verify step costs
  // ~1.4-1.8x a greedy step). NM5_SPEC_FB=W (default 8): switch once the last W steps accepted <= W/8 drafts.
  int fbw = getenv("NM5_SPEC_FB") ? atoi(getenv("NM5_SPEC_FB")) : 8, hist[64] = {0}, nstep = 0, wsum = 0;
  if (fbw > 64) fbw = 64;
  void *h = ENC3(pos, mpos, R); nm5_mtl_submit(h); chained = use3;
  while (1) {
    void *hn = NULL;   // next step encoded assuming every draft is accepted (then it has 2 drafts)
    int hn_ch = use3;
    if (ng + R < n) { adv_mamba(m, R - 1); hn_rr = use3 ? 3 : 2; hn = ENC3(pos + R, mpos + R, hn_rr); }
    nm5_mtl_wait(h); (*calls)++; G.gpu_ms += nm5_mtl_last_gpu_ms();
    if (G.dchk) {
      for (int r = 0; r < R; r++) { G.dchk_n++; G.dchk_bad += G.mdraft[r] != G.mchk[r]; }
      if (chained) { G.dchk_n++; G.dchk_bad += G.mdraft2[0] != G.mchk[32]; }
    }
    int a = 0;
    if ((int)G.am[0] == d1) { a = 1; if (R == 3 && (int)G.am[1] == d2) a = 2; }
    int stop = 0;
    for (int r = 0; r <= a && !stop; r++) {
      int t = (int)G.am[r]; out[ng++] = t; if (on_logits) on_logits(G.logits[0] + (size_t)r * V, V, ud);
      if (ng >= n || t == eos) stop = 1;
    }
    *acc += a;
    int full = a == R - 1;
    pos += a + 1; mpos += a + 1; y = (int)G.am[a]; d1 = (int)G.mdraft[a]; d2 = full && chained ? (int)G.mdraft2[0] : -1;
    if (R == 3 && a >= 1) { q3n++; q3a += a == 2; }
    if (q3w > 0 && q3n >= q3w) {
      if (q3a < q3t * q3n) { use3 = 0; off = 4 * q3w; G.d3_off++; }
      q3n = q3a = 0;
    }
    if (!use3 && --off <= 0) use3 = 1;
    if (!hn) adv_mamba(m, a);
    else if (!full) adv_mamba(m, a + 3 - (R - 1));   // undo the assumed advance, apply the real one
    if (stop) { if (hn) nm5_mtl_drop(hn); break; }
    if (fbw > 0) {
      wsum += a - hist[nstep % fbw]; hist[nstep % fbw] = a; nstep++;
      if (nstep >= fbw && wsum * 8 <= fbw) {   // collapse: finish with pipelined greedy (no re-entry)
        if (hn) nm5_mtl_drop(hn);
        if (getenv("NM5_DBG")) fprintf(stderr, "metal: spec acceptance collapsed after %d steps, greedy fallback\n", nstep);
        s->pos = pos; s->mpos = mpos;
        return decode_greedy(m, s, y, n, eos, out, ng, calls, on_logits, ud);
      }
    }
    G.tok[0][0] = y; G.tok[0][1] = d1; G.tok[0][2] = d2 >= 0 ? d2 : 0;
    int Rn = full && d2 >= 0 ? 3 : 2;
    if (full && hn && hn_rr == Rn && hn_ch == use3) { h = hn; chained = hn_ch; }
    else { if (hn) nm5_mtl_drop(hn); h = ENC3(pos, mpos, Rn); chained = use3; }
    R = Rn;
    nm5_mtl_submit(h);
  }
  #undef ENC3
  s->pos = pos; s->mpos = mpos;
  return ng;
}

// D2: exact-rollback test (methodology from actual-cpp tests/test-rs-rollback-exact.cpp, MIT; own code). NM5_RBTEST=1.
// A T=3 verify [y, t1, t2] keeps the Mamba conv/SSM state after rows 0/1/2 in 3 buffers; accepting a drafts keeps
// buffer a. Tier A (must be byte-exact): for each cut a, re-run the T=3 verify from the restored pre-step state with
// every row after the cut replaced by other tokens; the kept state (conv + SSM of all Mamba layers), the KV rows <= a
// and the logits rows <= a must not change (no leakage across the cut, batch-composition independent).
// Control: the same verify repeated must be byte-identical. Tier B: the same rows replayed as
// T=1 greedy steps: must be bit-identical too (gated since NM5_M1M=1; NM5_RBT_LOOSE=1 reports only).
static size_t cmp_bytes(const void *a, const void *b, size_t n) { size_t d = 0; const uint8_t *x = a, *y = b; for (size_t i = 0; i < n; i++) d += x[i] != y[i]; return d; }
static int rollback_test(model *m, state *s, int y) {
  int H = m->H, V = m->vocab, pos = s->pos, nl = m->n_layers, hd = m->head_dim, nkv = m->n_kv;
  size_t ssz = (size_t)m->m_heads * m->m_head_dim * m->d_state * 4, csz = (size_t)(m->d_conv - 1) * m->conv_dim * 4;
  char *snap_s = malloc(ssz * nl), *snap_c = malloc(csz * nl), *ck_s[2], *ck_c[2]; uint16_t *kv[2]; float *lg[2];
  for (int j = 0; j < 2; j++) { ck_s[j] = malloc(ssz * nl * 3); ck_c[j] = malloc(csz * nl * 3); kv[j] = malloc((size_t)nl * 3 * 2 * nkv * hd * 2); lg[j] = malloc((size_t)3 * V * 4); }
  float *lg1 = malloc((size_t)3 * V * 4);
  int cur0[512], t1 = getenv("NM5_RBT1") ? atoi(getenv("NM5_RBT1")) : 1010, t2 = getenv("NM5_RBT2") ? atoi(getenv("NM5_RBT2")) : 2026, fail = 0;
  for (int i = 0; i < nl; i++) if (m->L[i].type == L_MAMBA) {
    mlayer *g = &G.L[i]; cur0[i] = g->cur; memcpy(snap_s + ssz * i, g->ssm[g->cur], ssz); memcpy(snap_c + csz * i, g->cst[g->cur], csz);
  }
  #define RESTORE() for (int i = 0; i < nl; i++) if (m->L[i].type == L_MAMBA) { mlayer *g = &G.L[i]; g->cur = cur0[i]; \
    memcpy(g->ssm[g->cur], snap_s + ssz * i, ssz); memcpy(g->cst[g->cur], snap_c + csz * i, csz); }
  #define KVO(i, kvh, r) (((size_t)(kvh) * G.ctx + pos + (r)) * hd)
  #define KVD(i, r, kvh, v) (((((size_t)(i) * 3 + (r)) * 2 + (v)) * nkv + (kvh)) * hd)
  // run verify with tokens tk into slot j (state checkpoints, KV rows, logits)
  #define VERIFY(j, tk) do { RESTORE(); for (int r = 0; r < 3; r++) G.tok[0][r] = (tk)[r]; \
    nm5_mtl_begin(); G.ck2 = 1; nm5_mtl_embed(m->embed->data, m->embed->nbytes, G.tok[0], G.x, H, 3); layers(m, G.x, 3, pos, 0); G.ck2 = -1; \
    head(m, G.x, G.normf, 3, G.logits[0]); nm5_mtl_end(); memcpy(lg[j], G.logits[0], (size_t)3 * V * 4); \
    for (int i = 0; i < nl; i++) { mlayer *g = &G.L[i]; \
      if (m->L[i].type == L_MAMBA) for (int a_ = 0; a_ < 3; a_++) { memcpy(ck_s[j] + ssz * (i * 3 + a_), g->ssm[(g->cur + a_) % 3], ssz); memcpy(ck_c[j] + csz * (i * 3 + a_), g->cst[(g->cur + a_) % 3], csz); } \
      else if (m->L[i].type == L_ATTN) for (int r = 0; r < 3; r++) for (int h_ = 0; h_ < nkv; h_++) { \
        memcpy(kv[j] + KVD(i, r, h_, 0), g->Kc + KVO(i, h_, r), hd * 2); memcpy(kv[j] + KVD(i, r, h_, 1), g->Vc + KVO(i, h_, r), hd * 2); } } } while (0)
  int base[3] = {y, t1, t2};
  VERIFY(0, base);
  for (int a = 0; a < 3; a++) {
    int alt[3] = {y, a >= 1 ? t1 : t1 + 7, a >= 2 ? t2 : t2 + 7};   // a = 2: nothing after the cut -> repeat control
    VERIFY(1, alt);
    size_t dl = cmp_bytes(lg[0], lg[1], (size_t)(a + 1) * V * 4), ds = 0, dc = 0, dkv = 0;
    for (int i = 0; i < nl; i++) {
      if (m->L[i].type == L_MAMBA) { ds += cmp_bytes(ck_s[0] + ssz * (i * 3 + a), ck_s[1] + ssz * (i * 3 + a), ssz); dc += cmp_bytes(ck_c[0] + csz * (i * 3 + a), ck_c[1] + csz * (i * 3 + a), csz); }
      else if (m->L[i].type == L_ATTN) dkv += cmp_bytes(kv[0] + KVD(i, 0, 0, 0), kv[1] + KVD(i, 0, 0, 0), (size_t)(a + 1) * 2 * nkv * hd * 2);
    }
    int ok = !dl && !ds && !dc && !dkv; fail |= !ok;
    fprintf(stderr, "rbtest A accept=%d (%s): differing bytes logits %zu, ssm %zu, conv %zu, kv %zu -> %s\n", a,
            a < 2 ? "rows after cut replaced" : "repeat control", dl, ds, dc, dkv, ok ? "EXACT" : "DIFF");
  }
  // Tier B: T=1 replay of all 3 rows from the restored state
  RESTORE();
  for (int r = 0; r < 3; r++) {
    G.tok[0][0] = base[r];
    nm5_mtl_begin(); nm5_mtl_embed(m->embed->data, m->embed->nbytes, G.tok[0], G.x, H, 1); layers(m, G.x, 1, pos + r, -1);
    head(m, G.x, G.normf, 1, G.logits[0]); nm5_mtl_end(); memcpy(lg1 + (size_t)r * V, G.logits[0], (size_t)V * 4);
  }
  for (int r = 0; r < 3; r++) {
    float md = 0; int a3 = 0, a1 = 0;
    for (int v = 0; v < V; v++) { float d = fabsf(lg[0][(size_t)r * V + v] - lg1[(size_t)r * V + v]); if (d > md) md = d;
      if (lg[0][(size_t)r * V + v] > lg[0][(size_t)r * V + a3]) a3 = v; if (lg1[(size_t)r * V + v] > lg1[(size_t)r * V + a1]) a1 = v; }
    fprintf(stderr, "rbtest B row %d: T=3 verify vs T=1 replay max |logit diff| %.3g, argmax %d vs %d %s\n", r, md, a3, a1, a3 == a1 ? "same" : "DIFFERENT");
    if (md != 0 && !getenv("NM5_RBT_LOOSE")) fail = 1;   // with NM5_M1M=1 (default) verify rows == greedy steps bit for bit
  }
  RESTORE();
  #undef RESTORE
  #undef VERIFY
  #undef KVO
  #undef KVD
  free(snap_s); free(snap_c); free(lg1);
  for (int j = 0; j < 2; j++) { free(ck_s[j]); free(ck_c[j]); free(kv[j]); free(lg[j]); }
  return fail;
}

// Entry from gen.c (greedy only). Returns number of tokens in out.
int metal_decode(model *m, state *s, const int *ids, const float *prev_hid, const float *hid, int cached, int T, int y, int n, int eos, int spec,
                 int *out, int ng, double *stats, void (*on_logits)(const float *, int, void *), void *ud) {
  double calls = 0, acc = 0;
  nm5_mtl_counters_reset();
  if (getenv("NM5_RBTEST")) { int f = rollback_test(m, s, y); fprintf(stderr, "rbtest: %s\n", f ? "FAIL" : "PASS"); exit(f); }
  if (getenv("NM5_PROFILE")) { G.am[0] = G.am[1] = 1000; memset(G.x, 0, (size_t)TMAX * m->H * 4); for (int i = 0; i < TMAX * m->H; i++) G.x[i] = 0.01f * ((i * 7) % 13 - 6); profile(m); exit(0); }
  if (spec && m->has_mtp && G.kdraft >= 3) ng = decode_spec3(m, s, ids, prev_hid, hid, cached, T, y, n, eos, out, ng, &calls, &acc, on_logits, ud);
  else if (spec && m->has_mtp) ng = decode_spec(m, s, ids, prev_hid, hid, cached, T, y, n, eos, out, ng, &calls, &acc, on_logits, ud);
  else ng = decode_greedy(m, s, y, n, eos, out, ng, &calls, on_logits, ud);
  stats[2] = calls; stats[3] = acc;
  if (G.chain && G.ch_n) fprintf(stderr, "metal: chained 2nd draft (NM5_CHAIN=%d) correct %.0f / %.0f = %.1f%% given 1st accepted\n", G.chain, G.ch_ok, G.ch_n, 100 * G.ch_ok / G.ch_n);
  if (G.d3_off && getenv("NM5_DBG")) fprintf(stderr, "metal: adaptive depth switched to 1 draft %d times\n", G.d3_off);
  if (G.dchk) fprintf(stderr, "metal: draft shortlist argmax differs from full head in %.0f of %.0f drafts\n", G.dchk_bad, G.dchk_n);
  if (G.ovl && G.ovl_n) fprintf(stderr, "metal: verify rows share %.2f of %d experts per MoE layer (%.0f layer-steps)\n", G.ovl_sum / G.ovl_n, m->top_k, G.ovl_n);
  if (getenv("NM5_SYNC")) { double c[4]; nm5_mtl_counters(c); fprintf(stderr, "metal sync: %.0f steps, %.2f commits/step, %.2f waits/step, GPU busy %.2f ms/step, GPU idle gap %.3f ms/step (%.1f%%)\n", calls, c[0] / calls, c[1] / calls, c[3] / calls, c[2] / calls, 100 * c[2] / (c[2] + c[3])); }
  if (getenv("NM5_DBG")) fprintf(stderr, "metal decode: %.0f steps, GPU %.2f ms/step\n", calls, G.gpu_ms / (calls > 0 ? calls : 1));
  if (G.ovf) fprintf(stderr, "metal: max |fp16 relu2 activation| = %g (fp16 max 65504)\n", G.ovf_max);
  return ng;
}
void metal_ovf_report(void) { if (G.ovf) fprintf(stderr, "metal: max |fp16 relu2 activation| = %g (fp16 max 65504)\n", G.ovf_max); }
double metal_last_gpu_ms(void) { return nm5_mtl_last_gpu_ms(); }
#else
// CPU-only build (no METAL=1): g_metal is never set, this keeps model.c linking.
#include "engine.h"
#include <stdio.h>
#include <stdlib.h>
void metal_forward(model *m, const float *x, int T, int pos, float *hid, float *logits, int nlogits) {
  (void)m; (void)x; (void)T; (void)pos; (void)hid; (void)logits; (void)nlogits;
  fprintf(stderr, "metal_forward: built without METAL=1\n"); abort();
}
void metal_reset(model *m) { (void)m; }
void metal_state_save(model *m, float *ssm, float *conv) { (void)m; (void)ssm; (void)conv; }
void metal_state_restore(model *m, const float *ssm, const float *conv) { (void)m; (void)ssm; (void)conv; }
#endif
