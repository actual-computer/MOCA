// Native text tokenizer, chat template and image preprocessing via Actual Computer's toks (third_party/toks,
// Apache-2.0, pinned in .gitmodules). Replaces cua-eval's Python path (HF tokenizers + jinja + torch resize).
#include "tok.h"
#include "../third_party/toks/include/toks.h"
#include "../third_party/toks/include/toks_img.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static toks_ctx *T;
static void *scr;
static uint64_t scr_len;
static toks_img_ctx *I;

int tok_open(const char *dir) {
  if (T) return 0;
  toks_diag d = {0}; toks_load_opts o = {sizeof o, TOKS_TIER_AUTO, 0, 0, &d};
  char p[2048]; snprintf(p, sizeof p, "%s/tokenizer.json", dir);
  int64_t r = toks_load(&T, p, &o);
  if (r < 0) { fprintf(stderr, "toks: cannot load %s (%lld): %s\n", p, (long long)r, d.what); T = NULL; return -1; }
  return 0;
}

int tok_img_open(const char *dir) {
  if (I) return 0;
  toks_img_diag d = {0}; toks_img_load_opts o = {sizeof o, TOKS_IMG_TIER_AUTO, 0, 0, &d};
  char p[2048]; snprintf(p, sizeof p, "%s/preprocessor_config.json", dir);
  int64_t r = toks_img_load(&I, p, &o);
  if (r < 0) { fprintf(stderr, "toks_img: cannot load %s (%lld): %s\n", p, (long long)r, d.what); I = NULL; return -1; }
  return 0;
}

int *tok_encode(const char *text, size_t len, int *n) {
  uint64_t need = toks_scratch_bytes(T, len, 0);
  if (need > scr_len) { free(scr); scr = malloc(need); scr_len = need; scr && toks_scratch_init(T, scr, need, 0); }
  uint64_t cap = toks_encode_bound(T, len);
  uint32_t *u = malloc(cap * 4 + 4);
  // the engine renders the full chat text itself, so no post-processor (hf add_special_tokens=False)
  int64_t k = toks_encode(T, text, len, TOKS_NO_POSTPROCESS, u, cap, scr);
  if (k < 0 || (uint64_t)k > cap) { fprintf(stderr, "toks_encode failed (%lld)\n", (long long)k); free(u); return NULL; }
  int *ids = malloc(sizeof(int) * (k + 1)); for (int64_t i = 0; i < k; i++) ids[i] = (int)u[i];
  free(u); *n = (int)k; return ids;
}

char *tok_decode(const int *ids, int n, size_t *len) {
  uint32_t *u = malloc(sizeof(uint32_t) * (n + 1)); for (int i = 0; i < n; i++) u[i] = (uint32_t)ids[i];
  int64_t L = toks_decode(T, u, (uint64_t)n, 0, NULL, 0);
  if (L < 0) { free(u); return NULL; }
  char *s = malloc((size_t)L + 1); toks_decode(T, u, (uint64_t)n, 0, (uint8_t *)s, (uint64_t)L); s[L] = 0;
  free(u); if (len) *len = (size_t)L; return s;
}

// streaming detokenizer: one token in, the bytes that are now final out (hf decode_stream semantics)
static toks_stream st; static uint8_t sbuf[4096];
void tok_stream_begin(void) { toks_stream_init(T, &st, 0); }
size_t tok_stream_push(int id, const char **out) {
  uint32_t u = (uint32_t)id; int64_t k = toks_stream_push(T, &st, &u, 1, sbuf, sizeof sbuf);
  *out = (const char *)sbuf; return k > 0 ? (size_t)k : 0;
}
size_t tok_stream_end(const char **out) {
  int64_t k = toks_stream_flush(T, &st, sbuf, sizeof sbuf); *out = (const char *)sbuf; return k > 0 ? (size_t)k : 0;
}

// Chat template: the subset of the checkpoint's chat_template.jinja used for a single user turn
// (optional image first, then text), optional system message, add_generation_prompt=True, no tools.
// enable_thinking=0 renders '<think></think>'. Parity vs the jinja render is checked by cua-eval/toks_parity.py.
// The processor's image expansion ('<image>' -> '<img>' + n x '<image>' + '</img>') is applied in the same pass.
char *tok_chat(const char *system, const char *user_text, int n_img_tokens, int enable_thinking, size_t *sys_end, size_t *usr_end) {
  size_t L = strlen(user_text) + (system ? strlen(system) : 0) + (size_t)n_img_tokens * 7 + 256;
  char *s = malloc(L), *p = s;
  p += sprintf(p, "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n", system ? system : "");
  if (sys_end) *sys_end = (size_t)(p - s);
  if (n_img_tokens > 0) {
    p += sprintf(p, "<img>");
    for (int i = 0; i < n_img_tokens; i++) { memcpy(p, "<image>", 7); p += 7; }
    p += sprintf(p, "</img>");
  }
  p = stpcpy(p, user_text);
  if (usr_end) *usr_end = (size_t)(p - s);
  p += sprintf(p, "<|im_end|>\n<|im_start|>assistant\n%s", enable_thinking ? "<think>\n" : "<think></think>");
  return s;
}

// *normalized: 1 if toks applied mean/std (config keys image_mean/image_std), 0 if it returned x/255 only. toks 0.4.2
// does not read Nemotron's 'norm_mean'/'norm_std' keys, so for this checkpoint it returns x/255 and the engine's
// patchify applies the normalization once (vision_encode_ex prenorm=0).
float *tok_image(const char *path, int *H, int *W, int *ntok, int *normalized) {
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); return NULL; }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  if (n <= 0) { fclose(f); return NULL; }
  void *buf = malloc((size_t)n); if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(buf); return NULL; }
  fclose(f);
  toks_img_geo g; int64_t need = toks_img_encode_f32(I, buf, (uint64_t)n, NULL, 0, &g);
  if (need < 0) { fprintf(stderr, "toks_img: %s: %s\n", path, toks_img_strerror(need)); free(buf); return NULL; }
  float *px = malloc((size_t)need * 4);
  int64_t r = toks_img_encode_f32(I, buf, (uint64_t)n, px, (uint64_t)need, &g);
  free(buf);
  if (r < 0) { fprintf(stderr, "toks_img: %s: %s\n", path, toks_img_strerror(r)); free(px); return NULL; }
  *H = (int)g.padded_h; *W = (int)g.padded_w; *ntok = (int)g.n_tokens;
  toks_img_info inf = {0}; inf.size = sizeof inf; toks_img_get_info(I, &inf);
  *normalized = 0; for (int c = 0; c < 3; c++) if (inf.image_mean[c] != 0.f || inf.image_std[c] != 1.f) *normalized = 1;
  return px;
}
