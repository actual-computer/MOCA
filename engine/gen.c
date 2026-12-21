// Generation: prefill, decode, sampling, MTP self-speculative decoding.
#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int g_ckpt_t; extern float *g_ck_ssm, *g_ck_conv;
extern int g_metal;
int metal_decode(model *m, state *s, const int *ids, const float *hid, int T, int y, int n, int eos, int spec,
                 int *out, int ng, double *stats, void (*on_logits)(const float *, int, void *), void *ud);
void mtp_forward(model *m, state *s, const float *hid, const int *tok, int T, float *hid_out, float *logits);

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

// Generates up to n tokens after the prompt. ids: prompt (T). x: prompt embeddings. out: generated.
// stats[0]=prefill s, stats[1]=decode s, stats[2]=main forward calls in decode, stats[3]=drafts accepted.
// on_logits(step, logits) is called for each emitted token's distribution (for --dump-logits).
int generate(model *m, state *s, const int *ids, float *x, int T, int n, float temp, float top_p, uint64_t seed,
             int spec, int eos, int *out, double *stats, void (*on_logits)(const float *, int, void *), void *ud) {
  int H = m->H, V = m->vocab; uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ull;
  float *lg = malloc((size_t)V * 2 * 4), *hid = malloc((size_t)(T > 2 ? T : 2) * H * 4), *e = malloc((size_t)2 * H * 4);
  spec = spec && m->has_mtp;
  double t0 = now_s();
  prefill(m, s, x, T, lg, NULL, hid);
  stats[0] = now_s() - t0;
  memset(g_prof, 0, sizeof g_prof);
  int ng = 0; t0 = now_s(); double calls = 0, acc = 0;
  int y = sample(lg, V, temp, top_p, &rng); out[ng++] = y; if (on_logits) on_logits(lg, V, ud);
#ifdef HAVE_METAL
  if (g_metal && temp <= 0) {   // GPU: pipelined greedy / MTP speculative decode
    ng = metal_decode(m, s, ids, hid, T, y, n, eos, spec, out, ng, stats, on_logits, ud);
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
    // MTP over all prompt positions: (h_t, tok_{t+1}) for t < T
    float *dl = malloc((size_t)V * 4), *mh = malloc((size_t)H * 4);
    int *nt = malloc(sizeof(int) * T); for (int t = 0; t < T - 1; t++) nt[t] = ids[t + 1]; nt[T - 1] = y;
    mtp_forward(m, s, hid, nt, T, mh, dl); free(nt);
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
  free(lg); free(hid); free(e);
  return ng;
}
