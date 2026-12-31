// Generation: prefill, decode, sampling, MTP self-speculative decoding.
#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int g_ckpt_t; extern float *g_ck_ssm, *g_ck_conv;
extern int g_metal;
int metal_decode(model *m, state *s, const int *ids, const float *prev_hid, const float *hid, int cached, int T, int y, int n, int eos, int spec,
                 int *out, int ng, double *stats, void (*on_logits)(const float *, int, void *), void *ud);
void mtp_forward(model *m, state *s, const float *hid, const int *tok, int T, float *hid_out, float *logits);

void pcache_init(pcache *c) { memset(c, 0, sizeof *c); }

void pcache_free(pcache *c) {
  if (!c) return;
  for (int i = 0; i < PCACHE_SLOTS; i++) {
    free(c->slot[i].ids); free(c->slot[i].ssm); free(c->slot[i].conv); free(c->slot[i].last_hid);
  }
  memset(c, 0, sizeof *c);
}

void pcache_drop_after(pcache *c, int pos) {
  if (!c) return;
  for (int i = 0; i < PCACHE_SLOTS; i++)
    if (c->slot[i].valid && c->slot[i].len > pos) c->slot[i].valid = 0;
}

int pcache_match(const pcache *c, const model *m, const int *ids, int T, int need_mtp, const img_key *ik) {
  if (!c) return -1;
  int best = -1, blen = 0;
  for (int i = 0; i < PCACHE_SLOTS; i++) {
    const pckpt *ck = &c->slot[i];
    if (!ck->valid || ck->len <= blen || ck->len >= T) continue;
    if (need_mtp && m->has_mtp && !ck->has_mtp) continue;
    int req_img = 0;
    if (ik && ik->has_img && m->has_vision)
      for (int j = 0; j < ck->len; j++) if (ids[j] == m->img_token) { req_img = 1; break; }
    if (ck->has_img != req_img) continue;
    if (ck->has_img && (ck->img_h0 != ik->h0 || ck->img_h1 != ik->h1 || ck->img_size != ik->sz)) continue;
    if (memcmp(ck->ids, ids, (size_t)ck->len * sizeof(int)) == 0) { best = i; blen = ck->len; }
  }
  return best;
}

static void pcache_save_slot(pcache *c, int sl, model *m, const state *s, const int *ids, int len,
                             const float *last_hid, const img_key *ik) {
  pckpt *ck = &c->slot[sl];
  size_t ssz = (size_t)m->n_mamba * m->m_heads * m->m_head_dim * m->d_state;
  size_t csz = (size_t)m->n_mamba * (m->d_conv - 1) * m->conv_dim;
  if (!ck->ssm) ck->ssm = malloc(ssz * 4);
  if (!ck->conv) ck->conv = malloc(csz * 4);
  if (!ck->last_hid) ck->last_hid = malloc((size_t)m->H * 4);
  ck->ids = realloc(ck->ids, (size_t)len * sizeof(int));
  memcpy(ck->ids, ids, (size_t)len * sizeof(int));
  if (g_metal) metal_state_save(m, ck->ssm, ck->conv);
  else { memcpy(ck->ssm, s->ssm, ssz * 4); memcpy(ck->conv, s->conv, csz * 4); }
  memcpy(ck->last_hid, last_hid, (size_t)m->H * 4);
  ck->len = len; ck->has_mtp = 0; ck->has_img = 0;
  if (ik && ik->has_img && m->has_vision)
    for (int i = 0; i < len; i++) if (ids[i] == m->img_token) { ck->has_img = 1; break; }
  ck->img_h0 = ck->has_img ? ik->h0 : 0; ck->img_h1 = ck->has_img ? ik->h1 : 0;
  ck->img_size = ck->has_img ? ik->sz : 0;
  ck->valid = 1;
}

static void pcache_restore_slot(const pcache *c, int sl, model *m, state *s, int spec) {
  const pckpt *ck = &c->slot[sl];
  size_t ssz = (size_t)m->n_mamba * m->m_heads * m->m_head_dim * m->d_state;
  size_t csz = (size_t)m->n_mamba * (m->d_conv - 1) * m->conv_dim;
  if (g_metal) metal_state_restore(m, ck->ssm, ck->conv);
  else { memcpy(s->ssm, ck->ssm, ssz * 4); memcpy(s->conv, ck->conv, csz * 4); }
  s->pos = ck->len;
  s->mpos = (spec && m->has_mtp) ? ck->len - 1 : 0;
}

static uint64_t rng_next(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }
static float rng_f(uint64_t *s) { return (rng_next(s) >> 40) * (1.f / 16777216.f); }

typedef struct { float p; int i; } pi_t;
static int cmp_pi(const void *a, const void *b) { float d = ((const pi_t *)b)->p - ((const pi_t *)a)->p; return (d > 0) - (d < 0); }

// Test hook: if set, drafts are taken from this sequence (index = output position) to exercise
// the accept path deterministically.
const int *g_force_draft; int g_force_n;

int sample(const float *lg, int V, float temp, float top_p, uint64_t *rng) {
  int best = 0; for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
  if (temp <= 0) return best;
  pi_t *p = malloc(sizeof(pi_t) * V); double sum = 0;
  for (int i = 0; i < V; i++) { p[i].p = expf((lg[i] - lg[best]) / temp); p[i].i = i; sum += p[i].p; }
  qsort(p, V, sizeof(pi_t), cmp_pi);
  double cut = top_p * sum, acc = 0; int n = 0;
  while (n < V && (acc < cut || n == 0)) acc += p[n++].p;
  double r = rng_f(rng) * acc; int tok = p[n - 1].i; acc = 0;
  for (int i = 0; i < n; i++) { acc += p[i].p; if (r < acc) { tok = p[i].i; break; } }
  free(p); return tok;
}

// Prefill x[T*H] (embeddings, image rows already substituted). Fills logits of the last position;
// if all_logits != NULL also every position. Keeps the hidden states for MTP.
void prefill(model *m, state *s, float *x, int T, float *last_logits, float *all_logits, float *hid) {
  if (all_logits) { forward(m, s, x, T, hid, all_logits, T); memcpy(last_logits, all_logits + (size_t)(T - 1) * m->vocab, (size_t)m->vocab * 4); }
  else forward(m, s, x, T, hid, last_logits, 1);
}

// Generates up to n tokens after the prompt. ids: full prompt (T). x: embeddings for uncached suffix [cached..T-1].
// stats[0]=prefill s, stats[1]=decode s, stats[2]=main forward calls in decode, stats[3]=drafts accepted.
// on_logits(step, logits) is called for each emitted token's distribution (for --dump-logits).
int generate_cached(model *m, state *s, pcache *cache, const int *ids, float *x, int T,
                    int hit_slot, const int *save_slots, const int *save_lens, int nsave,
                    const img_key *ik, int n, float temp, float top_p, uint64_t seed,
                    int spec, int eos, int *out, double *stats,
                    void (*on_logits)(const float *, int, void *), void *ud) {
  int H = m->H, V = m->vocab; uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ull;
  spec = spec && m->has_mtp && !(g_metal && !(temp <= 0));
  int cached = (cache && hit_slot >= 0) ? cache->slot[hit_slot].len : 0;
  int Tu = T - cached;
  float *prev_hid = NULL;
  if (cached > 0) {
    prev_hid = malloc((size_t)H * 4);
    memcpy(prev_hid, cache->slot[hit_slot].last_hid, (size_t)H * 4);
    pcache_drop_after(cache, cached);
    pcache_restore_slot(cache, hit_slot, m, s, spec);
  } else if (cache) {
    pcache_drop_after(cache, 0);
    state_reset(m, s); if (g_metal) metal_reset(m);
  }
  float *lg = malloc((size_t)V * 2 * 4), *hid = malloc((size_t)(Tu > 2 ? Tu : 2) * H * 4), *e = malloc((size_t)2 * H * 4);
  double t0 = now_s();
  int cur = cached, saved[PCACHE_SLOTS], nsaved = 0;
  for (int k = 0; k < nsave; k++) {
    int L = save_lens[k], sl = save_slots[k];
    if (!cache || L <= cur || L >= T || sl < 0 || sl >= PCACHE_SLOTS) continue;
    int seg = L - cur;
    forward(m, s, x + (size_t)(cur - cached) * H, seg, hid + (size_t)(cur - cached) * H, NULL, 0);
    pcache_save_slot(cache, sl, m, s, ids, L, hid + (size_t)(L - 1 - cached) * H, ik);
    if (nsaved < PCACHE_SLOTS) saved[nsaved++] = sl;
    cur = L;
  }
  prefill(m, s, x + (size_t)(cur - cached) * H, T - cur, lg, NULL, hid + (size_t)(cur - cached) * H);
  stats[0] = now_s() - t0;
  memset(g_prof, 0, sizeof g_prof);
  int ng = 0; t0 = now_s(); double calls = 0, acc = 0;
  int y = sample(lg, V, temp, top_p, &rng); out[ng++] = y; if (on_logits) on_logits(lg, V, ud);
#ifdef HAVE_METAL
  if (g_metal && temp <= 0) {   // GPU: pipelined greedy / MTP speculative decode
    ng = metal_decode(m, s, ids, prev_hid, hid, cached, T, y, n, eos, spec, out, ng, stats, on_logits, ud);
    if (spec) for (int i = 0; i < nsaved; i++) cache->slot[saved[i]].has_mtp = 1;
    calls = stats[2]; acc = stats[3];
  } else
#endif
  if (!spec) {
    while (ng < n && y != eos) {
      embed_tokens(m, &y, 1, e);
      forward(m, s, e, 1, NULL, lg, 1); calls++;
      y = sample(lg, V, temp, top_p, &rng); out[ng++] = y; if (on_logits) on_logits(lg, V, ud);
    }
  } else {
    // MTP over uncached prompt positions + crossing pair (h_{cached-1}, ids[cached]) when cached > 0
    float *dl = malloc((size_t)V * 4), *mh = malloc((size_t)H * 4);
    int nmtp = cached > 0 ? (Tu + 1) : T;
    int *nt = malloc(sizeof(int) * nmtp);
    if (cached > 0) {
      float *mhid = malloc((size_t)nmtp * H * 4);
      memcpy(mhid, prev_hid, (size_t)H * 4);
      memcpy(mhid + H, hid, (size_t)Tu * H * 4);
      for (int t = 0; t < Tu; t++) nt[t] = ids[cached + t];
      nt[Tu] = y;
      mtp_forward(m, s, mhid, nt, nmtp, mh, dl);
      free(mhid);
    } else {
      for (int t = 0; t < T - 1; t++) nt[t] = ids[t + 1];
      nt[T - 1] = y;
      mtp_forward(m, s, hid, nt, T, mh, dl);
    }
    free(nt);
    for (int i = 0; i < nsaved; i++) cache->slot[saved[i]].has_mtp = 1;
    size_t ssz = (size_t)m->n_mamba * m->m_heads * m->m_head_dim * m->d_state, csz = (size_t)m->n_mamba * (m->d_conv - 1) * m->conv_dim;
    g_ck_ssm = malloc(ssz * 4); g_ck_conv = malloc(csz * 4);
    while (ng < n && y != eos) {
      int d = sample(dl, V, 0, 1, &rng);   // greedy draft
      if (g_force_draft && ng < g_force_n) d = g_force_draft[ng];
      int pair[2] = {y, d};
      embed_tokens(m, pair, 2, e);
      g_ckpt_t = 0; forward(m, s, e, 2, hid, lg, 2); g_ckpt_t = -1; calls++;
      int t1 = sample(lg, V, temp, top_p, &rng);
      out[ng++] = t1; if (on_logits) on_logits(lg, V, ud);
      if (t1 == d && ng < n && t1 != eos) {          // draft accepted: second row is valid too
        acc++;
        int t2 = sample(lg + V, V, temp, top_p, &rng);
        out[ng++] = t2; if (on_logits) on_logits(lg + V, V, ud);
        int mt[2] = {d, t2}; mtp_forward(m, s, hid, mt, 2, mh, dl); y = t2;
      } else {                                        // reject: roll back the second token
        memcpy(s->ssm, g_ck_ssm, ssz * 4); memcpy(s->conv, g_ck_conv, csz * 4); s->pos -= 1;
        mtp_forward(m, s, hid, &t1, 1, mh, dl); y = t1;
      }
    }
    free(dl); free(mh); free(g_ck_ssm); free(g_ck_conv); g_ck_ssm = g_ck_conv = NULL;
  }
  stats[1] = now_s() - t0; stats[2] = calls; stats[3] = acc;
  free(prev_hid); free(lg); free(hid); free(e);
  return ng;
}

int generate(model *m, state *s, const int *ids, float *x, int T, int n, float temp, float top_p, uint64_t seed,
             int spec, int eos, int *out, double *stats, void (*on_logits)(const float *, int, void *), void *ud) {
  return generate_cached(m, s, NULL, ids, x, T, -1, NULL, NULL, 0, NULL, n, temp, top_p, seed, spec, eos, out, stats, on_logits, ud);
}
