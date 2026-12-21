// Metal decode backend (NM5_BACKEND=metal): the whole 88-layer token step on the GPU through role G's
// shim (metal/nm5_metal.h), one command buffer per token, weights zero-copy from the model mmap.
// Mirrors model.c forward() for T=1; prefill runs token by token. GPU state (SSM, conv, fp16 KV) is
// separate from the CPU `state`.
#ifdef HAVE_METAL
#include "engine.h"
#include "../metal/nm5_metal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
  float *normw, *convw, *convb, *dtb, *A, *D, *gnw, *gb;
  uint64_t *tab; float *gs; const uint8_t *ebase; size_t espan;
  float *ssm, *cst; uint16_t *Kc, *Vc;
} mlayer;

static struct {
  int ok, ctx; mlayer *L; float *normf;
  float *x, *zx, *xbc, *dts, *ys, *logit, *wt, *r, *qv, *kk, *vv, *logits;
  uint32_t *idx; uint16_t *xh, *lat, *hb, *sh, *ah;
} G;

static float *dup_f(const float *src, int n) { float *p = nm5_mtl_alloc((size_t)n * 4); memcpy(p, src, (size_t)n * 4); return p; }

int metal_init(model *m, int ctx) {
  if (nm5_mtl_init(getenv("NM5_METALLIB") ? getenv("NM5_METALLIB") : "metal/build/nm5.metallib")) return -1;
  if (nm5_mtl_wrap((void *)m->map, m->map_bytes)) return -1;
  G.ctx = ctx; int H = m->H, NL = m->n_layers;
  G.L = calloc(NL, sizeof(mlayer)); if (!m->norm_fw) m->norm_fw = f32_copy(m->norm_f);
  G.normf = dup_f(m->norm_fw, H);
  for (int i = 0; i < NL; i++) {
    layer *l = &m->L[i]; mlayer *g = &G.L[i];
    if (!l->normw) l->normw = f32_copy(l->norm);
    g->normw = dup_f(l->normw, H);
    if (l->type == L_MAMBA) {
      g->convw = dup_f(l->convw, m->conv_dim * m->d_conv); g->convb = dup_f(l->convb, m->conv_dim);
      g->dtb = dup_f(l->dtb, m->m_heads); g->A = dup_f(l->A, m->m_heads); g->D = dup_f(l->Dv, m->m_heads);
      g->gnw = dup_f(l->gnormw, m->m_inner);
      g->ssm = nm5_mtl_alloc((size_t)m->m_heads * m->m_head_dim * m->d_state * 4);
      g->cst = nm5_mtl_alloc((size_t)(m->d_conv - 1) * m->conv_dim * 4);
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
  int IP = m->in_proj_dim, MI = m->m_inner, CD = m->conv_dim, NH = m->m_heads, E = m->n_experts;
  G.x = nm5_mtl_alloc(H * 4); G.zx = nm5_mtl_alloc(IP * 4); G.xbc = nm5_mtl_alloc(CD * 4);
  G.dts = nm5_mtl_alloc(NH * 4); G.ys = nm5_mtl_alloc(MI * 4); G.logit = nm5_mtl_alloc(E * 4);
  G.wt = nm5_mtl_alloc(64 * 4); G.idx = nm5_mtl_alloc(64 * 4); G.r = nm5_mtl_alloc(m->latent * 4);
  G.qv = nm5_mtl_alloc((size_t)m->n_heads * m->head_dim * 4);
  G.kk = nm5_mtl_alloc((size_t)m->n_kv * m->head_dim * 4); G.vv = nm5_mtl_alloc((size_t)m->n_kv * m->head_dim * 4);
  G.logits = nm5_mtl_alloc((size_t)m->vocab * 4);
  G.xh = nm5_mtl_alloc((size_t)(MI > H ? MI : H) * 2); G.lat = nm5_mtl_alloc(m->latent * 2);
  G.hb = nm5_mtl_alloc((size_t)m->top_k * m->moe_inter * 2); G.sh = nm5_mtl_alloc(m->sh_inter * 2);
  G.ah = nm5_mtl_alloc((size_t)m->n_heads * m->head_dim * 2);
  G.ok = 1;
  fprintf(stderr, "metal: %s, model wrapped (%.1f GB)\n", nm5_mtl_device_name(), m->map_bytes / 1e9);
  return 0;
}

// One token at position pos: x[H] embedding in, final hidden (pre norm_f) out to hid, logits to logits.
void metal_step(model *m, const float *x, int pos, float *hid, float *logits) {
  int H = m->H, IP = m->in_proj_dim, MI = m->m_inner, CD = m->conv_dim, NH = m->m_heads;
  memcpy(G.x, x, H * 4);
  nm5_mtl_begin();
  for (int i = 0; i < m->n_layers; i++) {
    layer *l = &m->L[i]; mlayer *g = &G.L[i];
    nm5_mtl_rmsnorm_h(G.x, g->normw, G.xh, H, m->eps);
    if (l->type == L_MAMBA) {
      nm5_mtl_fp8(l->in_proj->data, IP, H, l->in_proj->scale, G.xh, G.zx, 0);
      nm5_mtl_mamba_conv(G.zx, g->cst, g->convw, g->convb, G.xbc, g->dtb, G.dts, MI, CD, NH);
      nm5_mtl_mamba_ssm(g->ssm, G.xbc, G.dts, g->A, g->D, G.zx, G.ys, NH, m->m_head_dim, m->d_state, m->m_groups);
      nm5_mtl_group_rmsnorm_h(G.ys, g->gnw, G.xh, MI, MI / m->m_groups, m->eps);
      nm5_mtl_fp8(l->out_proj->data, H, MI, l->out_proj->scale, G.xh, G.x, NM5_ACCUM);
    } else if (l->type == L_ATTN) {
      int nq = m->n_heads, nkv = m->n_kv, hd = m->head_dim;
      nm5_mtl_fp8(l->q->data, nq * hd, H, l->q->scale, G.xh, G.qv, 0);
      nm5_mtl_fp8(l->k->data, nkv * hd, H, l->k->scale, G.xh, G.kk, 0);
      nm5_mtl_fp8(l->v->data, nkv * hd, H, l->v->scale, G.xh, G.vv, 0);
      nm5_mtl_kv_append(G.kk, G.vv, g->Kc, g->Vc, nkv, pos, G.ctx);
      nm5_mtl_attn(G.qv, g->Kc, g->Vc, G.ah, nq, nkv, pos + 1, G.ctx);
      nm5_mtl_fp8(l->o->data, H, nq * hd, l->o->scale, G.ah, G.x, NM5_ACCUM);
    } else {
      int E = m->n_experts, K = m->top_k, I = m->moe_inter, Lt = m->latent;
      nm5_mtl_bf16(l->gate->data, E, H, 1.0f, G.xh, G.logit, 0);
      nm5_mtl_router(G.logit, g->gb, G.idx, G.wt, E, K, m->routed_scale, m->norm_topk);
      nm5_mtl_bf16(l->fc1->data, Lt, H, 1.0f, G.xh, G.lat, NM5_HALF_OUT);
      nm5_mtl_moe_gpu(g->ebase, g->espan, g->tab, g->gs, E, G.idx, G.wt, K, I, Lt, G.lat, G.hb, G.r, 0);
      nm5_mtl_nvfp4(l->sh_up->data, m->sh_inter, H, l->sh_up->scale, G.xh, G.sh, NM5_RELU2 | NM5_HALF_OUT);
      nm5_mtl_nvfp4(l->sh_down->data, H, m->sh_inter, l->sh_down->scale, G.sh, G.x, NM5_ACCUM);
      nm5_mtl_f32_to_h(G.r, G.lat, Lt);
      nm5_mtl_bf16(l->fc2->data, H, Lt, 1.0f, G.lat, G.x, NM5_ACCUM);
    }
  }
  if (logits) {
    nm5_mtl_rmsnorm_h(G.x, G.normf, G.xh, H, m->eps);
    nm5_mtl_fp8(m->lm_head->data, m->vocab, H, m->lm_head->scale, G.xh, G.logits, 0);
  }
  nm5_mtl_end();
  if (hid) memcpy(hid, G.x, H * 4);
  if (logits) memcpy(logits, G.logits, (size_t)m->vocab * 4);
}
double metal_last_gpu_ms(void) { return nm5_mtl_last_gpu_ms(); }
#endif
