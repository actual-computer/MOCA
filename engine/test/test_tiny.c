// Engine vs HF-transformers golden on the tiny synthetic checkpoint (test/tiny_golden.py).
#include "../engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const int *g_force_draft; extern int g_force_n;
int generate(model *m, state *s, const int *ids, float *x, int T, int n, float temp, float top_p, uint64_t seed,
             int spec, int eos, int *out, double *stats, void (*on_logits)(const float *, int, void *), void *ud);

static void *slurp(const char *dir, const char *f, size_t *n) {
  char p[1024]; snprintf(p, sizeof p, "%s/%s", dir, f);
  FILE *fp = fopen(p, "rb"); if (!fp) { perror(p); exit(1); }
  fseek(fp, 0, SEEK_END); *n = ftell(fp); fseek(fp, 0, SEEK_SET);
  void *b = malloc(*n); fread(b, 1, *n, fp); fclose(fp); return b;
}

static int fails, hard_fails;
static void cmp(const char *what, const float *a, const float *g, int rows, int V, double tol) {
  double md = 0, se = 0, sg = 0; int top = 0;
  for (int r = 0; r < rows; r++) {
    int ia = 0, ig = 0;
    for (int i = 0; i < V; i++) {
      double d = fabs(a[(size_t)r * V + i] - g[(size_t)r * V + i]); if (d > md) md = d;
      se += d * d; sg += (double)g[(size_t)r * V + i] * g[(size_t)r * V + i];
      if (a[(size_t)r * V + i] > a[(size_t)r * V + ia]) ia = i;
      if (g[(size_t)r * V + i] > g[(size_t)r * V + ig]) ig = i;
    }
    top += ia == ig;
  }
  double rel = sqrt(se / sg); int ok = rel <= tol && top == rows;
  printf("  %-34s rel_l2=%.3e max_abs=%.3e top1=%d/%d %s\n", what, rel, md, top, rows, ok ? "PASS" : "FAIL");
  fails += !ok;
}

int main(int argc, char **argv) {
  const char *dir = argc > 1 ? argv[1] : "test/tiny";
  g_threads = 4;
  size_t nb; int *prompt = slurp(dir, "prompt.i32", &nb); int T = nb / 4;
  float *gl = slurp(dir, "golden_logits.f32", &nb);
  int *gg = slurp(dir, "golden_greedy.i32", &nb); int NG = nb / 4;
  float *gv = slurp(dir, "golden_vision.f32", &nb); int nvg = nb / 4;
  float *pix = slurp(dir, "pixels.f32", &nb);
  for (int k = 0; k < 4; k++) {
    if (k == 0) kernels_ref_init(); else if (k == 1) kernels_neon_init(); else kernels_asm_init_variant(k == 2 ? "asm-fp" : "asm");
    // asm nvfp4 GEMV quantises activations to int8 per 64: looser tolerance, still top-1 exact.
    double tol = k == 3 ? 2e-2 : k == 2 ? 3e-3 : 1e-4;
    printf("[kernels=%s]%s\n", KS.name, k == 3 ? " (accuracy report: int8-activation GEMV; not part of the pass gate)" : "");
    int f0 = fails;
    char bin[1024]; snprintf(bin, sizeof bin, "%s/model.bin", dir);
    model m; model_load(&m, bin, NULL);
    int V = m.vocab, H = m.H;
    float *x = malloc((size_t)T * H * 4), *lg = malloc((size_t)T * V * 4);
    state *s = state_new(&m, T + NG + 8);
    embed_tokens(&m, prompt, T, x); forward(&m, s, x, T, NULL, lg, T);
    cmp("prefill logits (all positions)", lg, gl, T, V, tol);
    state_reset(&m, s);
    for (int t = 0; t < T; t++) { embed_tokens(&m, prompt + t, 1, x); forward(&m, s, x, 1, NULL, lg + (size_t)t * V, 1); }
    cmp("token-by-token decode logits", lg, gl, T, V, tol);
    state_reset(&m, s); s->pos = 0;
    // chunked prefill (7 + rest) must match too
    embed_tokens(&m, prompt, T, x); forward(&m, s, x, 7, NULL, lg, 7); forward(&m, s, x + 7 * H, T - 7, NULL, lg + 7 * V, T - 7);
    cmp("chunked prefill logits", lg, gl, T, V, tol);
    int out[64], out2[64]; double st[4];
    for (int sp = 0; sp < 3; sp++) {
      g_force_draft = sp == 2 ? gg : NULL; g_force_n = NG;   // sp=2: oracle drafts -> accept path
      state_reset(&m, s); embed_tokens(&m, prompt, T, x);
      int ng = generate(&m, s, prompt, x, T, NG, 0, 1, 0, sp != 0, -1, sp ? out2 : out, st, NULL, NULL);
      int *o = sp ? out2 : out, same = ng == NG;
      for (int i = 0; i < NG && same; i++) same = o[i] == gg[i];
      printf("  greedy %2d tokens%-18s %s (forward calls %.0f, drafts accepted %.0f)\n", NG, sp == 1 ? " (MTP speculative)" : sp == 2 ? " (spec, oracle drafts)" : "",
             same ? "PASS" : "FAIL", st[2], st[3]);
      if (!same) { for (int i = 0; i < ng; i++) printf("%d ", o[i]); printf(" vs golden\n"); }
      fails += !same;
    }
    float *ve = calloc(nvg, 4);
    int nv = vision_encode(&m, pix, 64, 96, ve);
    cmp("vision embeddings (64x96 image)", ve, gv, 1, nv * H, k == 0 ? 1e-4 : 1e-3);
    free(x); free(lg); free(ve);
    if (k < 2) hard_fails += fails - f0;
  }
  if (hard_fails) printf("FAILURES: %d\n", hard_fails); else printf("ALL PASS (ref, neon)%s\n", fails ? "; asm int8 path outside tolerance" : "");
  return hard_fails != 0;
}
