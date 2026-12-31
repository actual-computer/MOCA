// Prefix-cache / conversation-memory tests on the tiny synthetic model (ref + neon, with and without --spec).
#include "../engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void mtp_forward(model *m, state *s, const float *hid, const int *tok, int T, float *hid_out, float *logits);

static uint64_t rng = 0x123456789abcdef0ull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)rng; }
static int rtok(int V, int skip) { int t; do { t = (int)(rnd() % (uint32_t)V); } while (t == skip); return t; }

typedef struct { float *buf; int n, V; } lrec_t;
static void rec_cb(const float *lg, int V, void *ud) {
  lrec_t *r = ud; memcpy(r->buf + (size_t)r->n * V, lg, (size_t)V * 4); r->n++;
}

static void fill_emb(model *m, const int *ids, int cached, int T, const float *ve, int nve, float *x) {
  embed_tokens(m, ids + cached, T - cached, x);
  if (!ve || !m->has_vision) return;
  int k = 0;
  for (int i = 0; i < T; i++) if (ids[i] == m->img_token) {
    if (i >= cached && k < nve) memcpy(x + (size_t)(i - cached) * m->H, ve + (size_t)k * m->H, (size_t)m->H * 4);
    k++;
  }
}

static int run_fresh(model *m, const int *ids, int T, const float *ve, int nve, int n, int spec, int *out, float *lg) {
  state *s = state_new(m, T + n + 8);
  float *x = malloc((size_t)T * m->H * 4);
  fill_emb(m, ids, 0, T, ve, nve, x);
  lrec_t lr = {lg, 0, m->vocab}; double st[4];
  int ng = generate(m, s, ids, x, T, n, 0, 1, 0, spec, -1, out, st, rec_cb, &lr);
  free(x); state_free(s); return ng;
}

static int run_turn(model *m, state *s, pcache *c, const int *ids, int T, int L0, int L1,
                    const float *ve, int nve, const img_key *ik, int n, int spec,
                    int *out, float *lg, int *cached_out) {
  if (T + n > s->max_ctx) return -1;
  int hit = pcache_match(c, m, ids, T, spec, ik);
  int cached = hit >= 0 ? c->slot[hit].len : 0;
  if (cached_out) *cached_out = cached;
  float *x = malloc((size_t)(T - cached) * m->H * 4);
  fill_emb(m, ids, cached, T, ve, nve, x);
  int slots[2], lens[2], ns = 0;
  if (L0 > 0 && L0 < T) { slots[ns] = 0; lens[ns++] = L0; }
  if (L1 > L0 && L1 < T) { slots[ns] = 1; lens[ns++] = L1; }
  lrec_t lr = {lg, 0, m->vocab}; double st[4];
  int ng = generate_cached(m, s, c, ids, x, T, hit, slots, lens, ns, ik, n, 0, 1, 0, spec, -1, out, st, rec_cb, &lr);
  free(x); return ng;
}

static int cmp_runs(const int *o1, const int *o2, const float *l1, const float *l2, int ng, int V, int *bit_eq, double *md) {
  int tok_ok = 1; *bit_eq = 1; *md = 0;
  for (int i = 0; i < ng; i++) if (o1[i] != o2[i]) tok_ok = 0;
  for (size_t i = 0; i < (size_t)ng * V; i++) {
    double d = fabs(l1[i] - l2[i]); if (d > *md) *md = d;
    if (memcmp(&l1[i], &l2[i], 4) != 0) *bit_eq = 0;
  }
  return tok_ok && *bit_eq;
}

static int fails;
static void report(const char *what, int ok, int bit_eq, double md, const char *note) {
  printf("  %-44s %s (bit_exact=%d max_diff=%.3e%s%s)\n", what, ok ? "PASS" : "FAIL", bit_eq, md, note && *note ? ", " : "", note ? note : "");
  fails += !ok;
}

static void test_mtp_logits_exact(model *m) {
  int V = m->vocab, H = m->H, L = 12, T = 20;
  int ids[32]; for (int i = 0; i < T; i++) ids[i] = rtok(V, m->img_token);
  int y = rtok(V, m->img_token);
  // Fresh MTP over all T positions
  state *sf = state_new(m, T + 8);
  float *xf = malloc((size_t)T * H * 4), *hf = malloc((size_t)T * H * 4), *dlf = malloc((size_t)V * 4);
  embed_tokens(m, ids, T, xf); forward(m, sf, xf, T, hf, NULL, 0);
  int nt[32]; for (int i = 0; i < T - 1; i++) nt[i] = ids[i + 1]; nt[T - 1] = y;
  mtp_forward(m, sf, hf, nt, T, NULL, dlf);
  // Checkpointed MTP: populate rows 0..L-2 in turn 1, continue from L-1 with saved h_{L-1} in turn 2
  state *sc = state_new(m, T + 8);
  float *xc = malloc((size_t)T * H * 4), *hc = malloc((size_t)T * H * 4), *dlc = malloc((size_t)V * 4);
  embed_tokens(m, ids, L, xc); forward(m, sc, xc, L, hc, NULL, 0);
  float *h_last = malloc((size_t)H * 4); memcpy(h_last, hc + (size_t)(L - 1) * H, (size_t)H * 4);
  int nt1[32]; for (int i = 0; i < L - 1; i++) nt1[i] = ids[i + 1];
  mtp_forward(m, sc, hc, nt1, L - 1, NULL, NULL);   // populates MTP KV 0..L-2 (mpos = L-1)
  // Continue from pos = L, mpos = L-1
  embed_tokens(m, ids + L, T - L, xc); forward(m, sc, xc, T - L, hc, NULL, 0);
  int nmtp = T - L + 1;
  float *mh = malloc((size_t)nmtp * H * 4);
  memcpy(mh, h_last, (size_t)H * 4); memcpy(mh + H, hc, (size_t)(T - L) * H * 4);
  int nt2[32]; for (int i = 0; i < T - L; i++) nt2[i] = ids[L + i]; nt2[T - L] = y;
  mtp_forward(m, sc, mh, nt2, nmtp, NULL, dlc);
  int bit_eq = 1; double md = 0;
  for (int i = 0; i < V; i++) {
    double d = fabs(dlf[i] - dlc[i]); if (d > md) md = d;
    if (memcmp(&dlf[i], &dlc[i], 4) != 0) bit_eq = 0;
  }
  report("MTP continuation draft logits", bit_eq, bit_eq, md, "mpos L-1 + crossing pair");
  free(xf); free(hf); free(dlf); free(xc); free(hc); free(dlc); free(h_last); free(mh);
  state_free(sf); state_free(sc);
}

static void run_suite(model *m) {
  int V = m->vocab, H = m->H, N = 8, CTX = 256;
  int o1[16], o2[16];
  float *l1 = malloc((size_t)N * V * 4), *l2 = malloc((size_t)N * V * 4);

  // 1. Random multi-turn conversations (2..6 turns), with and without --spec
  for (int spec = 0; spec <= 1; spec++) {
    int all_ok = 1, all_bit = 1, total_turns = 0, hits = 0; double wmd = 0;
    for (int conv = 0; conv < 8; conv++) {
      int nturns = 2 + (int)(rnd() % 5);   // 2..6 turns
      state *s = state_new(m, CTX); pcache c; pcache_init(&c);
      int ids[256], end_tok[8];
      int sys_len = 4 + (int)(rnd() % 8);
      for (int i = 0; i < sys_len; i++) ids[i] = rtok(V, m->img_token);
      for (int i = 0; i < 6; i++) end_tok[i] = rtok(V, m->img_token);
      int ulen = sys_len;
      for (int t = 0; t < nturns; t++) {
        int add = 4 + (int)(rnd() % 12);
        for (int i = 0; i < add; i++) ids[ulen + i] = rtok(V, m->img_token);
        int prev_u = ulen; ulen += add;
        int T = ulen + 6; for (int i = 0; i < 6; i++) ids[ulen + i] = end_tok[i];
        int cached = 0;
        int ng1 = run_turn(m, s, &c, ids, T, sys_len, ulen, NULL, 0, NULL, N, spec, o1, l1, &cached);
        int ng2 = run_fresh(m, ids, T, NULL, 0, N, spec, o2, l2);
        int be = 1; double md = 0;
        int ok = ng1 == ng2 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
        if (t > 0 && cached != prev_u) ok = 0;
        if (t > 0 && cached == prev_u) hits++;
        if (md > wmd) wmd = md;
        all_ok &= ok; all_bit &= be; total_turns++;
      }
      pcache_free(&c); state_free(s);
    }
    char note[64]; snprintf(note, sizeof note, "%d turns, %d prefix hits", total_turns, hits);
    report(spec ? "random 2..6-turn conversations (--spec)" : "random 2..6-turn conversations (greedy)", all_ok, all_bit, wmd, note);
  }

  test_mtp_logits_exact(m);

  // 2. Edge cases (both spec=0 and spec=1)
  for (int spec = 0; spec <= 1; spec++) {
    state *s = state_new(m, 64); pcache c; pcache_init(&c);
    int p[64], L0 = 8, L1 = 24, T = 30, cached = 0, be = 1; double md = 0;
    for (int i = 0; i < T; i++) p[i] = rtok(V, m->img_token);

    // Seed turn
    int ng1 = run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);
    int ng2 = run_fresh(m, p, T, NULL, 0, N, spec, o2, l2);
    int ok = ng1 == ng2 && cached == 0 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    // Identical prompt twice -> must hit L1
    ng1 = run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);
    ok &= ng1 == ng2 && cached == L1 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    report(spec ? "identical prompt twice (--spec)" : "identical prompt twice", ok, be, md, "");

    // Prompt that is EXACTLY the checkpoint (T == L1) -> cannot reuse L1, falls back to L0
    ng1 = run_turn(m, s, &c, p, L1, L0, L1 - 2, NULL, 0, NULL, N, spec, o1, l1, &cached);
    ng2 = run_fresh(m, p, L1, NULL, 0, N, spec, o2, l2);
    ok = ng1 == ng2 && cached == L0 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    report(spec ? "prompt exactly == checkpoint (--spec)" : "prompt exactly == checkpoint", ok, be, md, "falls back to ck0");

    // Re-seed full prompt T=30 (L0=8, L1=24)
    run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);
    // Shorter prompt after longer (T=18, same system L0=8) -> falls back to L0
    int pshort[32]; memcpy(pshort, p, 18 * sizeof(int));
    ng1 = run_turn(m, s, &c, pshort, 18, L0, 14, NULL, 0, NULL, N, spec, o1, l1, &cached);
    ng2 = run_fresh(m, pshort, 18, NULL, 0, N, spec, o2, l2);
    ok = ng1 == ng2 && cached == L0 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    report(spec ? "shorter prompt after longer (--spec)" : "shorter prompt after longer", ok, be, md, "");

    // Re-seed full prompt T=30 (L0=8, L1=24)
    run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);
    // Change in the middle (index 15, between L0 and L1) -> falls back to L0
    int pmid[64]; memcpy(pmid, p, (size_t)T * sizeof(int)); pmid[15] = (pmid[15] + 1) % V;
    ng1 = run_turn(m, s, &c, pmid, T, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);
    ng2 = run_fresh(m, pmid, T, NULL, 0, N, spec, o2, l2);
    ok = ng1 == ng2 && cached == L0 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    report(spec ? "change in the middle (--spec)" : "change in the middle", ok, be, md, "");

    // Re-seed full prompt T=30 (L0=8, L1=24)
    run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);
    // Change in the last token before checkpoint (index L1-1 = 23) -> falls back to L0
    int plast[64]; memcpy(plast, p, (size_t)T * sizeof(int)); plast[L1 - 1] = (plast[L1 - 1] + 1) % V;
    ng1 = run_turn(m, s, &c, plast, T, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);
    ng2 = run_fresh(m, plast, T, NULL, 0, N, spec, o2, l2);
    ok = ng1 == ng2 && cached == L0 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    // Also change last token before ck0 (index L0-1 = 7) -> must miss both (cached == 0)
    plast[L0 - 1] = (plast[L0 - 1] + 1) % V;
    ng1 = run_turn(m, s, &c, plast, T, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);
    ng2 = run_fresh(m, plast, T, NULL, 0, N, spec, o2, l2);
    ok &= ng1 == ng2 && cached == 0 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    report(spec ? "change last token before ckpt (--spec)" : "change last token before ckpt", ok, be, md, "");

    // Context full + error between two good requests
    run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);
    int ovf = run_turn(m, s, &c, p, 60, L0, L1, NULL, 0, NULL, N, spec, o1, l1, &cached);   // 60 + 8 > 64 -> -1
    // Good request right after the error must still reuse L1 cleanly
    int pnext[64]; memcpy(pnext, p, (size_t)L1 * sizeof(int));
    for (int i = L1; i < 36; i++) pnext[i] = rtok(V, m->img_token);
    ng1 = run_turn(m, s, &c, pnext, 36, L0, 30, NULL, 0, NULL, N, spec, o1, l1, &cached);
    ng2 = run_fresh(m, pnext, 36, NULL, 0, N, spec, o2, l2);
    ok = ovf == -1 && ng1 == ng2 && cached == L1 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    report(spec ? "context full + error between good (--spec)" : "context full + error between good", ok, be, md, "");

    pcache_free(&c); state_free(s);
  }

  // 3. Image prefix reuse & hash mismatch rejection
  if (m->has_vision) {
    state *s = state_new(m, 64); pcache c; pcache_init(&c);
    int p[40], L0 = 6, L1 = 22, T = 28, nve = 6, cached = 0, be = 1; double md = 0;
    for (int i = 0; i < T; i++) p[i] = rtok(V, m->img_token);
    for (int i = 0; i < nve; i++) p[L0 + 1 + i] = m->img_token;
    float *ve1 = malloc((size_t)nve * H * 4), *ve2 = malloc((size_t)nve * H * 4);
    for (int i = 0; i < nve * H; i++) { ve1[i] = 0.05f * (float)((i * 7) % 19 - 9); ve2[i] = -0.05f * (float)((i * 11) % 17 - 8); }
    img_key k1 = {1, 0x1111, 0x2222, 100, 64, 96, nve}, k2 = {1, 0x3333, 0x4444, 100, 64, 96, nve};
    // Turn 1 with image 1
    int ng1 = run_turn(m, s, &c, p, T, L0, L1, ve1, nve, &k1, N, 1, o1, l1, &cached);
    int ng2 = run_fresh(m, p, T, ve1, nve, N, 1, o2, l2);
    int ok = ng1 == ng2 && cached == 0 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    // Turn 2 with SAME image 1 (pass ve=NULL to prove vision rows were NOT recomputed!)
    int p2[40]; memcpy(p2, p, (size_t)L1 * sizeof(int)); for (int i = L1; i < 32; i++) p2[i] = rtok(V, m->img_token);
    ng1 = run_turn(m, s, &c, p2, 32, L0, 26, NULL, 0, &k1, N, 1, o1, l1, &cached);
    ng2 = run_fresh(m, p2, 32, ve1, nve, N, 1, o2, l2);
    ok &= ng1 == ng2 && cached == L1 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    // Turn 3 with DIFFERENT image 2 (same token ids!) -> must reject ck1, reuse ck0
    ng1 = run_turn(m, s, &c, p2, 32, L0, 26, ve2, nve, &k2, N, 1, o1, l1, &cached);
    ng2 = run_fresh(m, p2, 32, ve2, nve, N, 1, o2, l2);
    ok &= ng1 == ng2 && cached == L0 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    report("image prefix reuse & hash mismatch", ok, be, md, "same->ck1(no vis), diff->ck0");
    free(ve1); free(ve2); pcache_free(&c); state_free(s);
  }

  // 4. Cross-mode: spec=0 checkpoint must NOT be reused by spec=1 (MTP KV was not populated)
  {
    state *s = state_new(m, 64); pcache c; pcache_init(&c);
    int p[40], L0 = 8, L1 = 22, T = 28, cached = 0, be = 1; double md = 0;
    for (int i = 0; i < T; i++) p[i] = rtok(V, m->img_token);
    run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, 0, o1, l1, &cached);
    int ng1 = run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, 1, o1, l1, &cached);
    int ng2 = run_fresh(m, p, T, NULL, 0, N, 1, o2, l2);
    int ok = cached == 0 && ng1 == ng2 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    // Now spec=1 saved MTP-ready ckpts; next spec=1 turn MUST hit L1
    ng1 = run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, 1, o1, l1, &cached);
    ok &= cached == L1 && ng1 == ng2 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    report("cross-mode spec=0 -> spec=1 MTP guard", ok, be, md, "no reuse w/o MTP, then hits");
    pcache_free(&c); state_free(s);
  }

  // 5. Fault-injection proof: a checkpoint without its conv state MUST fail comparison
  {
    state *s = state_new(m, 64); pcache c; pcache_init(&c);
    int p[40], L0 = 8, L1 = 22, T = 28, cached = 0, be = 1; double md = 0;
    for (int i = 0; i < T; i++) p[i] = rtok(V, m->img_token);
    run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, 0, o1, l1, &cached);
    size_t csz = (size_t)m->n_mamba * (m->d_conv - 1) * m->conv_dim; memset(c.slot[1].conv, 0, csz * 4);
    int ng1 = run_turn(m, s, &c, p, T, L0, L1, NULL, 0, NULL, N, 0, o1, l1, &cached);
    int ng2 = run_fresh(m, p, T, NULL, 0, N, 0, o2, l2);
    int matched = ng1 == ng2 && cmp_runs(o1, o2, l1, l2, ng1, V, &be, &md);
    int caught = cached == L1 && !matched && md > 1e-4;
    report("fault proof: lost conv state detected", caught, be, md, caught ? "diverged as expected" : "NOT DETECTED");
    pcache_free(&c); state_free(s);
  }

  free(l1); free(l2);
}

static void test_json(void) {
  static const struct { const char *s; int ok; } c[] = {{"{\"a\":\"x\\ny\"}", 1}, {"\"\\ud83d\\ude00\"", 1}, {"\"a\\u0000b\"", 0}, {"[[1,2],[3", 0}};
  int bad = 0;
  for (size_t i = 0; i < sizeof c / sizeof *c; i++) { jval *v = json_parse(c[i].s, strlen(c[i].s)); bad += !v == c[i].ok; json_free(v); }
  size_t n = 200000; char *deep = malloc(n); memset(deep, '[', n); jval *v = json_parse(deep, n); bad += v != NULL; json_free(v); free(deep);
  report("request JSON: NUL and deep nesting refused", !bad, 0, 0, bad ? "wrong result" : "");
}

int main(int argc, char **argv) {
  const char *dir = argc > 1 ? argv[1] : "test/tiny";
  g_threads = 4;
  char bin[1024]; snprintf(bin, sizeof bin, "%s/model.bin", dir);
  test_json();
  model m; model_load(&m, bin, NULL);
  for (int k = 0; k < 2; k++) {
    if (k == 0) kernels_ref_init(); else kernels_neon_init();
    printf("[kernels=%s]\n", KS.name);
    run_suite(&m);
  }
  printf("test_memory: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
  return fails != 0;
}
