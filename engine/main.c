// m5: Nemotron 3.5 Super VL inference CLI (role C). See ARCH.md and CONTRACT.md section 5.
#include "engine.h"
#include "tok.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <pthread.h>

int sample(const float *lg, int V, float temp, float top_p, uint64_t *rng);
int generate(model *m, state *s, const int *ids, float *x, int T, int n, float temp, float top_p, uint64_t seed,
             int spec, int eos, int *out, double *stats, void (*on_logits)(const float *, int, void *), void *ud);

static void usage(void) {
  fprintf(stderr,
    "usage: m5 --model <dir|model.bin> [--config f] (--prompt-ids f | --ids 1,2,3) [--n N]\n"
    "          [--temp T] [--top-p P] [--seed S] [--spec] [--image f.f32|f.ppm --image-hw HxW]\n"
    "          [--dump-logits f.f32] [--dump-prompt-logits f.f32] [--kernels ref|neon|asm]\n"
    "          [--threads N] [--ctx N] [--bench] [--eos ID]\n"
    "   or: m5 --model <dir> --prompt TEXT [--system TEXT] [--think] [--image shot.png|.jpg] [--hf-dir D] [--ids-out f]\n"
    "       native path (toks): chat template + tokenizer + PNG/JPEG preprocessing in C; prints the decoded answer\n"
    "       (--bench: JSON on stderr). D holds tokenizer.json + preprocessor_config.json (default: model dir,\n"
    "       $NM5_HF_DIR, then <model dir>/../nemotron-nvfp4).\n"
    "prompt ids: whitespace/comma separated ints; every id == img_context_token_id is replaced, in\n"
    "order, by one vision embedding row (512x512 -> 256 rows).\n");
  exit(2);
}

static int *read_ids(const char *s, int *n, int isfile) {
  char *txt = (char *)s;
  if (isfile) {
    FILE *f = fopen(s, "rb"); if (!f) { perror(s); exit(1); }
    fseek(f, 0, SEEK_END); long L = ftell(f); fseek(f, 0, SEEK_SET);
    txt = malloc(L + 1); fread(txt, 1, L, f); txt[L] = 0; fclose(f);
  }
  int cap = 1024, k = 0; int *ids = malloc(sizeof(int) * cap);
  for (char *p = txt; *p;) {
    while (*p && (*p < '0' || *p > '9')) p++;
    if (!*p) break;
    if (k == cap) ids = realloc(ids, sizeof(int) * (cap *= 2));
    ids[k++] = (int)strtol(p, &p, 10);
  }
  *n = k; return ids;
}

static int is_encoded_image(const char *p) {   // PNG / JPEG / GIF / WebP magic -> libtoks_img
  unsigned char h[12] = {0}; FILE *f = fopen(p, "rb"); if (!f) return 0; size_t n = fread(h, 1, 12, f); fclose(f);
  return n >= 4 && ((h[0] == 0x89 && h[1] == 'P') || (h[0] == 0xFF && h[1] == 0xD8) || !memcmp(h, "GIF8", 4) || !memcmp(h, "RIFF", 4));
}

static const char *find_hf_dir(const char *mpath, const char *want) {
  static char buf[1200]; struct stat st; char d[1024];
  if (want) return want;
  if (!stat(mpath, &st) && S_ISDIR(st.st_mode)) snprintf(d, sizeof d, "%s", mpath);
  else { snprintf(d, sizeof d, "%s", mpath); char *sl = strrchr(d, '/'); if (sl) *sl = 0; else strcpy(d, "."); }
  const char *cand[3] = {d, getenv("NM5_HF_DIR"), NULL}; char up[1100]; snprintf(up, sizeof up, "%s/../nemotron-nvfp4", d); cand[2] = up;
  for (int i = 0; i < 3; i++) if (cand[i]) { snprintf(buf, sizeof buf, "%s/tokenizer.json", cand[i]); if (!stat(buf, &st)) { snprintf(buf, sizeof buf, "%s", cand[i]); return buf; } }
  return NULL;
}

// toks compiles tokenizer.json at load (~160 ms here): do it on a thread while the model maps and Metal initializes.
static const char *g_tokdir; static int g_tokrc = -1;
static void *tok_open_thread(void *a) { (void)a; g_tokrc = g_tokdir ? tok_open(g_tokdir) : -1; return NULL; }

static char *slurp_text(const char *p) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  fseek(f, 0, SEEK_END); long L = ftell(f); fseek(f, 0, SEEK_SET);
  char *t = malloc(L + 1); fread(t, 1, L, f); t[L] = 0; fclose(f); return t;
}

// image: raw f32 [3,H,W] in [0,1] or binary PPM (P6, 8-bit) already resized to multiples of 32. PNG/JPEG/GIF/WebP
// files go through libtoks_img instead (is_encoded_image), resized per preprocessor_config.json.
static float *read_image(const char *p, int *H, int *W) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  char mg[3] = {0}; fread(mg, 1, 2, f);
  if (!strcmp(mg, "P6")) {
    int mx; if (fscanf(f, "%d %d %d", W, H, &mx) != 3) { fprintf(stderr, "bad ppm\n"); exit(1); }
    fgetc(f);
    size_t n = (size_t)*W * *H; unsigned char *b = malloc(n * 3); fread(b, 1, n * 3, f);
    float *px = malloc(n * 3 * 4);
    for (size_t i = 0; i < n; i++) for (int c = 0; c < 3; c++) px[c * n + i] = b[i * 3 + c] / (float)mx;
    free(b); fclose(f); return px;
  }
  fseek(f, 0, SEEK_SET);
  size_t n = (size_t)3 * *H * *W; float *px = malloc(n * 4);
  if (fread(px, 4, n, f) != n) { fprintf(stderr, "image size mismatch (need --image-hw)\n"); exit(1); }
  fclose(f); return px;
}

// Called by generate() right after each token is stored in out[]: dumps its logits and/or prints its text at once.
typedef struct { FILE *dump; const int *out; int i, text; } emit_t;
static void emit_cb(const float *lg, int V, void *ud) {
  emit_t *e = ud; int id = e->out[e->i++];
  if (e->dump) fwrite(lg, 4, V, e->dump);
  if (e->text) { const char *q; size_t k = tok_stream_push(id, &q); if (k) { fwrite(q, 1, k, stdout); fflush(stdout); } }
}

int main(int argc, char **argv) {
  const char *mpath = NULL, *cfg = NULL, *pfile = NULL, *ids_s = NULL, *dump = NULL, *dumpp = NULL, *img = NULL, *kern = "neon";
  const char *prompt = NULL, *system = NULL, *hfdir = NULL, *ids_out = NULL, *dumpv = NULL; int think = 0;
  int plen = 0, n = 32, spec = 0, bench = 0, ctx = 0, eos = -2, ih = 512, iw = 512; float temp = 0, top_p = 1; uint64_t seed = 0;
  for (int i = 1; i < argc; i++) {
    const char *a = argv[i]; const char *v = i + 1 < argc ? argv[i + 1] : NULL;
#define ARG(name) (!strcmp(a, name) && v && ++i)
    if (ARG("--model")) mpath = v; else if (ARG("--config")) cfg = v;
    else if (ARG("--prompt-ids")) pfile = v; else if (ARG("--ids")) ids_s = v;
    else if (ARG("--n")) n = atoi(v); else if (ARG("--prompt-len")) plen = atoi(v); else if (ARG("--temp")) temp = atof(v); else if (ARG("--top-p")) top_p = atof(v);
    else if (ARG("--seed")) seed = strtoull(v, 0, 10); else if (!strcmp(a, "--spec")) spec = 1;
    else if (ARG("--image")) img = v; else if (ARG("--image-hw")) sscanf(v, "%dx%d", &ih, &iw);
    else if (ARG("--dump-logits")) dump = v; else if (ARG("--dump-prompt-logits")) dumpp = v;
    else if (ARG("--kernels")) kern = v; else if (ARG("--threads")) g_threads = atoi(v);
    else if (ARG("--ctx")) ctx = atoi(v); else if (!strcmp(a, "--bench")) bench = 1; else if (ARG("--eos")) eos = atoi(v);
    else if (ARG("--prompt")) prompt = v; else if (ARG("--prompt-file")) prompt = slurp_text(v);
    else if (ARG("--system")) system = v; else if (!strcmp(a, "--think")) think = 1;
    else if (ARG("--hf-dir")) hfdir = v; else if (ARG("--ids-out")) ids_out = v; else if (ARG("--dump-vision")) dumpv = v;
    else usage();
  }
  if (!mpath || (!pfile && !ids_s && !plen && !prompt)) usage();
  pthread_t tokth; int tokth_on = 0;
  if (prompt) { g_tokdir = find_hf_dir(mpath, hfdir); tokth_on = !pthread_create(&tokth, NULL, tok_open_thread, NULL); }
  if (!g_threads) { int nc = 0; size_t l = sizeof nc; sysctlbyname("hw.activecpu", &nc, &l, 0, 0); g_threads = nc > 0 ? nc : 8; }
  if (!strcmp(kern, "ref")) kernels_ref_init(); else if (!strcmp(kern, "neon")) kernels_neon_init();
  else if (!kernels_asm_init_variant(kern)) { fprintf(stderr, "asm kernels not linked, using neon\n"); kernels_neon_init(); }

  char bin[1024]; struct stat st;
  if (!stat(mpath, &st) && S_ISDIR(st.st_mode)) snprintf(bin, sizeof bin, "%s/model.bin", mpath); else snprintf(bin, sizeof bin, "%s", mpath);
  double t0 = now_s();
  model m; model_load(&m, bin, cfg);
  double tload = now_s() - t0;
  if (eos == -2) eos = 11;

  int T; int *ids; double ttok = 0, timg = 0; float *ipx = NULL; int iH = 0, iW = 0, intok = 0, prenorm = 0;
  if (img && is_encoded_image(img)) {   // PNG/JPEG straight in: libtoks_img decode + Nemotron-VL resize + normalize
    const char *d = find_hf_dir(mpath, hfdir); if (!d || tok_img_open(d)) { fprintf(stderr, "no preprocessor_config.json (use --hf-dir)\n"); return 1; }
    double t = now_s(); ipx = tok_image(img, &iH, &iW, &intok, &prenorm); timg = now_s() - t;
    if (!ipx) return 1;
  }
  char *ptxt = NULL;
  if (prompt) {   // tokenized after Metal init (tokenizer loads on a thread meanwhile); ctx from a byte bound
    if (img && !ipx) { fprintf(stderr, "--prompt with --image needs a PNG/JPEG/GIF/WebP file\n"); return 1; }
    double t = now_s(); ptxt = tok_chat(system, prompt, intok, think); ttok = now_s() - t;
    // byte-level BPE: at most one id per byte, and each 7-byte <image> is one id
    T = (int)(strlen(ptxt) - 6 * (size_t)intok); ids = NULL;
  } else if (plen) {   // bench: deterministic pseudo-random prompt (LCG), ids in [1000, 100000)
    T = plen; ids = malloc(sizeof(int) * T); uint64_t r = 12345;
    for (int i = 0; i < T; i++) { r = r * 6364136223846793005ull + 1442695040888963407ull; ids[i] = 1000 + (int)((r >> 33) % 99000); }
  } else ids = pfile ? read_ids(pfile, &T, 1) : read_ids(ids_s, &T, 0);
  if (!ctx) ctx = T + n + 8;
  state *s = state_new(&m, ctx);
  { extern int g_metal; int metal_init(model *m, int ctx); const char *b = getenv("NM5_BACKEND");
    if (b && !strcmp(b, "metal")) {
#ifdef HAVE_METAL
      if (metal_init(&m, ctx)) { fprintf(stderr, "metal init failed\n"); return 1; }
      g_metal = 1; KS.name = "metal";
      if (spec && temp > 0) { fprintf(stderr, "metal backend: --spec is greedy only, disabled\n"); spec = 0; }
#else
      fprintf(stderr, "built without Metal (make METAL=1)\n"); return 1;
#endif
    } }
  if (prompt) {
    if (tokth_on) pthread_join(tokth, NULL);
    if (g_tokrc) { fprintf(stderr, "no tokenizer.json (use --hf-dir)\n"); return 1; }
    double t = now_s(); int Tb = T; ids = tok_encode(ptxt, strlen(ptxt), &T); ttok += now_s() - t; free(ptxt);
    if (!ids) return 1;
    if (T > Tb) { fprintf(stderr, "prompt token bound exceeded (%d > %d)\n", T, Tb); return 1; }
  }
  for (int i = 0; i < T; i++) if (ids[i] < 0 || ids[i] >= m.vocab) { fprintf(stderr, "token id %d out of range\n", ids[i]); return 1; }
  float *x = malloc((size_t)T * m.H * 4); embed_tokens(&m, ids, T, x);
  double tvis = 0;
  if (img) {
    int H = ih, W = iw; float *px = ipx ? ipx : read_image(img, &H, &W); if (ipx) { H = iH; W = iW; }
    float *ve = malloc((size_t)(H / 32) * (W / 32) * m.H * 4);
    double tv = now_s(); int nv = vision_encode_ex(&m, px, H, W, prenorm, ve); tvis = now_s() - tv;
    if (dumpv) {   // vision rows only, then exit (parity path)
      if (nv > 0) { FILE *f = fopen(dumpv, "wb"); fwrite(ve, 4, (size_t)nv * m.H, f); fclose(f); }
      fprintf(stderr, "vision: %d rows, img_prep %.2f ms, vision %.3f s\n", nv, timg * 1e3, tvis); return nv > 0 ? 0 : 1; }
    if (nv < 0) { fprintf(stderr, "vision_encode failed (%d): image must be HxW multiples of 32\n", nv); return 1; }
    int k = 0; for (int i = 0; i < T; i++) if (ids[i] == m.img_token) { if (k < nv) memcpy(x + (size_t)i * m.H, ve + (size_t)k * m.H, m.H * 4); k++; }
    if (k != nv) fprintf(stderr, "warn: prompt has %d image tokens, vision produced %d rows\n", k, nv);
    free(px); free(ve);
  }
  if (dumpp) {   // all prompt-position logits, then exit (accuracy eval path)
    float *lg = malloc((size_t)T * m.vocab * 4);
    forward(&m, s, x, T, NULL, lg, T);
    FILE *f = fopen(dumpp, "wb"); fwrite(lg, 4, (size_t)T * m.vocab, f); fclose(f);
    fprintf(stderr, "wrote %d x %d prompt logits to %s\n", T, m.vocab, dumpp);
    return 0;
  }
  g_prof_on = bench; double tgen0 = now_s();
  FILE *df = dump ? fopen(dump, "wb") : NULL;
  int *out = malloc(sizeof(int) * (n + 2)); double stt[4];
  emit_t em = {df, out, 0, prompt != NULL};   // text: decoded by toks' streaming detokenizer (hf decode_stream semantics)
  if (prompt) tok_stream_begin();
  int ng = generate(&m, s, ids, x, T, n, temp, top_p, seed, spec, eos, out, stt, df || prompt ? emit_cb : NULL, &em);
  double tgen = now_s() - tgen0; if (df) fclose(df);
  if (ids_out) { FILE *f = fopen(ids_out, "w"); for (int i = 0; i < ng; i++) fprintf(f, "%d%c", out[i], i + 1 < ng ? ' ' : '\n'); fclose(f); }
  FILE *bo = stdout;
  if (prompt) {   // what the detokenizer still holds, then the final newline
    const char *q; size_t k;
    if ((k = tok_stream_end(&q))) fwrite(q, 1, k, stdout);
    fputc('\n', stdout); fflush(stdout); bo = stderr;
  } else for (int i = 0; i < ng; i++) printf("%d%c", out[i], i + 1 < ng ? ' ' : '\n');
  double dec = ng > 1 ? (ng - 1) / stt[1] : 0;
  if (bench)
    fprintf(bo, "{\"engine\":\"m5\",\"tok_s\":%.6f,\"img_prep_s\":%.6f,\"img_hw\":[%d,%d],\"image_tokens\":%d,", ttok, timg, iH, iW, intok);
  if (bench)
    fprintf(bo, "\"kernels\":\"%s\",\"threads\":%d,\"spec\":%d,\"prompt_tokens\":%d,\"gen_tokens\":%d,"
           "\"load_s\":%.3f,\"vision_s\":%.3f,\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.3f,\"decode_forward_calls\":%.0f,"
           "\"draft_accepted\":%.0f,\"prefill_s\":%.3f,\"gen_s\":%.3f,\"e2e_s\":%.3f,", KS.name, g_threads, spec && m.has_mtp, T, ng, tload, tvis, T / stt[0], dec, stt[2], stt[3],
           stt[0], tgen, ttok + timg + tvis + tgen);
  if (bench) {
    int cnt[3] = {0}; for (int i = 0; i < m.n_layers; i++) cnt[m.L[i].type]++;
    double c = stt[2] > 0 ? stt[2] : 1;
    fprintf(bo, "\"ms_per_call\":{\"mamba_layer\":%.3f,\"moe_layer\":%.3f,\"attn_layer\":%.3f,\"lm_head\":%.3f}}\n",
           cnt[0] ? g_prof[0] / c / cnt[0] * 1e3 : 0, cnt[1] ? g_prof[1] / c / cnt[1] * 1e3 : 0,
           cnt[2] ? g_prof[2] / c / cnt[2] * 1e3 : 0, g_prof[3] / c * 1e3);
  }
  return 0;
}
