// m5: Nemotron 3.5 Super VL inference CLI (role C). See ARCH.md and CONTRACT.md section 5.
#include "engine.h"
#include "tok.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <pthread.h>

int sample(const float *lg, int V, float temp, float top_p, uint64_t *rng);
extern int g_metal;
int metal_init(model *m, int ctx);

static void usage(void) {
  fprintf(stderr,
    "usage: m5 --model <dir|model.bin> [--config f] (--prompt-ids f | --ids 1,2,3) [--n N]\n"
    "          [--temp T] [--top-p P] [--seed S] [--spec] [--image f.f32|f.ppm --image-hw HxW]\n"
    "          [--dump-logits f.f32] [--dump-prompt-logits f.f32] [--kernels ref|neon|asm]\n"
    "          [--threads N] [--ctx N] [--bench] [--eos ID]\n"
    "   or: m5 --model <dir> --prompt TEXT [--system TEXT] [--think] [--image shot.png|.jpg] [--hf-dir D] [--ids-out f]\n"
    "   or: m5 --model <dir> --serve [--ctx N] [--no-cache] [--hf-dir D] [--kernels ...] [--threads N]\n"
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
  if (isfile) free(txt);
  *n = k; return ids;
}

static int is_encoded_image(const char *p) {   // PNG / JPEG / GIF / WebP magic -> libtoks_img
  unsigned char h[12] = {0}; FILE *f = fopen(p, "rb"); if (!f) return 0; size_t n = fread(h, 1, 12, f); fclose(f);
  return n >= 4 && ((h[0] == 0x89 && h[1] == 'P') || (h[0] == 0xFF && h[1] == 0xD8) || !memcmp(h, "GIF8", 4) || !memcmp(h, "RIFF", 4));
}

static int hash_file(const char *p, uint64_t *h0, uint64_t *h1, size_t *sz) {
  struct stat st; if (stat(p, &st) || !S_ISREG(st.st_mode)) return -1;
  FILE *f = fopen(p, "rb"); if (!f) return -1;
  uint64_t a = 14695981039346656037ull, b = 0x9e3779b97f4a7c15ull; size_t tot = 0;
  unsigned char buf[16384]; size_t n;
  while ((n = fread(buf, 1, sizeof buf, f)) > 0) {
    tot += n;
    for (size_t i = 0; i < n; i++) {
      a = (a ^ buf[i]) * 1099511628211ull;
      b = (b ^ buf[i]) * 0xbf58476d1ce4e5b9ull + 0x94d049bb133111ebull;
    }
  }
  int err = ferror(f); fclose(f);
  if (err) return -1;
  *h0 = a; *h1 = b ^ (uint64_t)tot; *sz = tot; return 0;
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
static float *read_image(const char *p, int *H, int *W, char *ebuf, size_t esz) {
  FILE *f = fopen(p, "rb"); if (!f) { snprintf(ebuf, esz, "cannot open image: %s", p); return NULL; }
  char mg[3] = {0}; fread(mg, 1, 2, f);
  if (!strcmp(mg, "P6")) {
    int mx; if (fscanf(f, "%d %d %d", W, H, &mx) != 3 || *W <= 0 || *H <= 0 || mx <= 0) { fclose(f); snprintf(ebuf, esz, "bad ppm"); return NULL; }
    fgetc(f);
    size_t n = (size_t)*W * *H; unsigned char *b = malloc(n * 3);
    if (!b || fread(b, 1, n * 3, f) != n * 3) { free(b); fclose(f); snprintf(ebuf, esz, "truncated ppm"); return NULL; }
    float *px = malloc(n * 3 * 4);
    for (size_t i = 0; i < n; i++) for (int c = 0; c < 3; c++) px[c * n + i] = b[i * 3 + c] / (float)mx;
    free(b); fclose(f); return px;
  }
  fseek(f, 0, SEEK_SET);
  size_t n = (size_t)3 * *H * *W; float *px = malloc(n * 4);
  if (!px || fread(px, 4, n, f) != n) { free(px); fclose(f); snprintf(ebuf, esz, "image size mismatch (need --image-hw)"); return NULL; }
  fclose(f); return px;
}

static void write_frame(char kind, const void *data, size_t n) {
  printf("%c %zu\n", kind, n);
  if (n) fwrite(data, 1, n, stdout);
  fflush(stdout);
}

static void err_out(int serve, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void err_out(int serve, const char *fmt, ...) {
  char buf[1024]; va_list ap; va_start(ap, fmt); int n = vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
  if (n < 0) n = 0; if ((size_t)n >= sizeof buf) n = (int)(sizeof buf - 1);
  if (serve) write_frame('E', buf, (size_t)n);
  else fprintf(stderr, "%s\n", buf);
}

// Longest token prefix of ids[0..T-1] that the first plen bytes of the text also give on their own and when `probe` follows.
static int find_prefix_len(const int *ids, int T, const char *pre, size_t plen, const char *probe) {
  int na = 0, *a = tok_encode(pre, plen, &na);
  if (!a) return 0;
  int L = 0; while (L < T - 1 && L < na && ids[L] == a[L]) L++;
  free(a);
  if (probe && L > 0) {
    size_t pl = strlen(probe); char *tmp = malloc(plen + pl + 1);
    memcpy(tmp, pre, plen); memcpy(tmp + plen, probe, pl + 1);
    int nb = 0, *b = tok_encode(tmp, plen + pl, &nb); free(tmp);
    if (!b) return 0;
    int k = 0; while (k < L && k < nb && ids[k] == b[k]) k++;
    L = k; free(b);
  }
  return L;
}

// Called by generate() right after each token is stored in out[]: dumps its logits and/or prints its text at once.
typedef struct { FILE *dump; const int *out; int i, text, serve; } emit_t;
static void emit_cb(const float *lg, int V, void *ud) {
  emit_t *e = ud; int id = e->out[e->i++];
  if (e->dump) fwrite(lg, 4, V, e->dump);
  if (e->text) {
    const char *q; size_t k = tok_stream_push(id, &q);
    if (k) { if (e->serve) write_frame('T', q, k); else { fwrite(q, 1, k, stdout); fflush(stdout); } }
  }
}

typedef struct {
  model m; state *s; pcache cache;
  const char *mpath, *hfdir;
  int ctx, use_cache, img_ready;
  double tload;
} engine_ctx;

typedef struct {
  const char *prompt, *system, *img, *dump, *dumpp, *ids_out, *dumpv;
  int *ids_in; int T_in, T_bound;
  size_t sys_end, usr_end;   // byte offsets in the chat text, see tok_chat
  char *ptxt_pre; float *ipx_pre; int iH_pre, iW_pre, intok_pre, prenorm_pre; double ttok_pre, timg_pre;
  int n, spec, think, eos, ih, iw, bench, serve;
  float temp, top_p; uint64_t seed;
} req_t;

static int run_request(engine_ctx *ec, req_t *r) {
  model *m = &ec->m;
  int T = 0, *ids = NULL, own_ids = 0, iH = 0, iW = 0, intok = 0, prenorm = 0, img_decoded = 0;
  double ttok = r->ttok_pre, timg = r->timg_pre, tvis = 0;
  float *ipx = r->ipx_pre; char *ptxt = r->ptxt_pre;
  img_key ik = {0}; int have_hash = 0;
  if (ipx) { iH = r->iH_pre; iW = r->iW_pre; intok = r->intok_pre; prenorm = r->prenorm_pre; img_decoded = 1; }
  if (r->serve && r->n < 1) { err_out(r->serve, "invalid n (%d)", r->n); goto fail; }

  if (r->img) {
    if (hash_file(r->img, &ik.h0, &ik.h1, &ik.sz)) { err_out(r->serve, "cannot open image: %s", r->img); goto fail; }
    ik.has_img = 1; have_hash = 1;
    if (!img_decoded) {
      if (ec->use_cache && r->prompt && !r->dumpv && ec->cache.last_img.has_img &&
          ec->cache.last_img.h0 == ik.h0 && ec->cache.last_img.h1 == ik.h1 && ec->cache.last_img.sz == ik.sz) {
        iH = ec->cache.last_img.ih; iW = ec->cache.last_img.iw; intok = ec->cache.last_img.intok;
        ik = ec->cache.last_img;
      } else if (is_encoded_image(r->img)) {
        const char *d = find_hf_dir(ec->mpath, ec->hfdir);
        if (!d || tok_img_open(d)) { err_out(r->serve, "no preprocessor_config.json (use --hf-dir)"); goto fail; }
        double t = now_s(); ipx = tok_image(r->img, &iH, &iW, &intok, &prenorm); timg = now_s() - t;
        if (!ipx) { err_out(r->serve, "bad image: %s", r->img); goto fail; }
        img_decoded = 1; ik.ih = iH; ik.iw = iW; ik.intok = intok;
        if (ec->use_cache) ec->cache.last_img = ik;
      } else if (r->prompt) {
        err_out(r->serve, "--prompt with --image needs a PNG/JPEG/GIF/WebP file"); goto fail;
      }
    } else { ik.ih = iH; ik.iw = iW; ik.intok = intok; if (ec->use_cache) ec->cache.last_img = ik; }
  }

  if (r->prompt) {
    if (!ptxt) { double t = now_s(); ptxt = tok_chat(r->system, r->prompt, intok, r->think, &r->sys_end, &r->usr_end); ttok += now_s() - t; }
    double t = now_s(); ids = tok_encode(ptxt, strlen(ptxt), &T); ttok += now_s() - t; own_ids = 1;
    if (!ids) { err_out(r->serve, "tokenize failed"); goto fail; }
    if (r->T_bound && T > r->T_bound) { err_out(r->serve, "prompt token bound exceeded (%d > %d)", T, r->T_bound); goto fail; }
  } else { ids = r->ids_in; T = r->T_in; }

  if (T <= 0) { err_out(r->serve, "empty prompt"); goto fail; }
  for (int i = 0; i < T; i++) if (ids[i] < 0 || ids[i] >= m->vocab) { err_out(r->serve, "token id %d out of range", ids[i]); goto fail; }
  long long need = r->dumpp ? T : (long long)T + r->n;
  if (need > ec->ctx) {
    if (r->serve) {
      char ob[256];
      int on = snprintf(ob, sizeof ob,
        "{\"need\":%lld,\"ctx\":%d,\"message\":\"context overflow: request needs %lld tokens (prompt %d + n %d), ctx is %d\"}",
        need, ec->ctx, need, T, r->dumpp ? 0 : r->n, ec->ctx);
      if (on < 0) on = 0; if ((size_t)on >= sizeof ob) on = (int)(sizeof ob - 1);
      write_frame('O', ob, (size_t)on);
    } else {
      err_out(0, "context overflow: request needs %lld tokens (prompt %d + n %d), ctx is %d", need, T, r->dumpp ? 0 : r->n, ec->ctx);
    }
    goto fail;
  }

  int spec = r->spec;
  if (g_metal && spec && !(r->temp <= 0)) { if (!r->serve) fprintf(stderr, "metal backend: --spec is greedy only, disabled\n"); spec = 0; }

  int hit = -1, cached = 0, slots[PCACHE_SLOTS], lens[PCACHE_SLOTS], nsave = 0;
  if (ec->use_cache && r->prompt) {
    int L0 = find_prefix_len(ids, T, ptxt, r->sys_end, "\n");   // before the image and the user text; its last "\n" may merge with the text
    int L1 = find_prefix_len(ids, T, ptxt, r->usr_end, NULL);    // after the user text; the template goes on with a special token
    if (L0 > 0 && L0 < T) { slots[nsave] = 0; lens[nsave++] = L0; }
    if (L1 > L0 && L1 < T) { slots[nsave] = 1; lens[nsave++] = L1; }
    hit = pcache_match(&ec->cache, m, ids, T, spec && m->has_mtp, have_hash ? &ik : NULL);
    cached = hit >= 0 ? ec->cache.slot[hit].len : 0;
  } else if (r->serve) {
    state_reset(m, ec->s); if (g_metal) metal_reset(m);
  }
  int lit = 0;   // image tokens written out in the text before the image: they are text, not image rows
  if (ptxt && r->img) for (const char *q = ptxt; (q = strstr(q, "<image>")) && q < ptxt + r->sys_end; q += 7) lit++;
  free(ptxt); ptxt = NULL;

  int Tu = T - cached;
  float *x = malloc((size_t)Tu * m->H * 4);
  embed_tokens(m, ids + cached, Tu, x);
  if (r->img) {
    int need_vis = r->dumpv != NULL;
    if (!need_vis && m->has_vision) for (int i = cached; i < T; i++) if (ids[i] == m->img_token) { need_vis = 1; break; }
    if (need_vis) {
      int H = r->ih, W = r->iw; char ebuf[256] = "bad image";
      if (!img_decoded && is_encoded_image(r->img)) {
        const char *d = find_hf_dir(ec->mpath, ec->hfdir);
        if (!d || tok_img_open(d)) { free(x); err_out(r->serve, "no preprocessor_config.json (use --hf-dir)"); goto fail; }
        double t = now_s(); ipx = tok_image(r->img, &iH, &iW, &intok, &prenorm); timg += now_s() - t;
        if (!ipx) { free(x); err_out(r->serve, "bad image: %s", r->img); goto fail; }
        img_decoded = 1;
      }
      float *px = ipx ? ipx : read_image(r->img, &H, &W, ebuf, sizeof ebuf);
      if (ipx) { H = iH; W = iW; }
      if (!px) { free(x); err_out(r->serve, "%s", ebuf); goto fail; }
      float *ve = malloc((size_t)(H / 32) * (W / 32) * m->H * 4);
      double tv = now_s(); int nv = vision_encode_ex(m, px, H, W, prenorm, ve); tvis = now_s() - tv;
      if (r->dumpv) {
        if (nv > 0) { FILE *f = fopen(r->dumpv, "wb"); fwrite(ve, 4, (size_t)nv * m->H, f); fclose(f); }
        fprintf(stderr, "vision: %d rows, img_prep %.2f ms, vision %.3f s\n", nv, timg * 1e3, tvis);
        free(px); ipx = NULL; free(ve); free(x); if (own_ids) free(ids); return nv > 0 ? 0 : -1;
      }
      if (nv < 0) { free(px); ipx = NULL; free(ve); free(x); err_out(r->serve, "vision_encode failed (%d): image must be HxW multiples of 32", nv); goto fail; }
      int k = -lit;
      for (int i = 0; i < T; i++) if (ids[i] == m->img_token) {
        if (i >= cached && k >= 0 && k < nv) memcpy(x + (size_t)(i - cached) * m->H, ve + (size_t)k * m->H, (size_t)m->H * 4);
        k++;
      }
      if (k != nv) fprintf(stderr, "warn: prompt has %d image tokens, vision produced %d rows\n", k, nv);
      free(px); ipx = NULL; free(ve);
    } else { free(ipx); ipx = NULL; }
  }
  if (r->dumpp) {
    float *lg = malloc((size_t)T * m->vocab * 4);
    forward(m, ec->s, x, T, NULL, lg, T);
    FILE *f = fopen(r->dumpp, "wb"); fwrite(lg, 4, (size_t)T * m->vocab, f); fclose(f);
    fprintf(stderr, "wrote %d x %d prompt logits to %s\n", T, m->vocab, r->dumpp);
    free(lg); free(x); if (own_ids) free(ids); return 0;
  }

  memset(g_prof, 0, sizeof g_prof); g_prof_on = r->bench || r->serve;
  double tgen0 = now_s();
  FILE *df = r->dump ? fopen(r->dump, "wb") : NULL;
  int *out = malloc(sizeof(int) * (r->n + 2)); double stt[4] = {0};
  emit_t em = {df, out, 0, r->prompt != NULL, r->serve};
  if (r->prompt) tok_stream_begin();
  int ng = generate_cached(m, ec->s, ec->use_cache ? &ec->cache : NULL, ids, x, T, hit, slots, lens, nsave,
                           have_hash ? &ik : NULL, r->n, r->temp, r->top_p, r->seed, spec, r->eos, out, stt,
                           df || r->prompt ? emit_cb : NULL, &em);
  double tgen = now_s() - tgen0; if (df) fclose(df);
  if (r->ids_out) { FILE *f = fopen(r->ids_out, "w"); for (int i = 0; i < ng; i++) fprintf(f, "%d%c", out[i], i + 1 < ng ? ' ' : '\n'); fclose(f); }
  FILE *bo = stdout;
  if (r->prompt) {
    const char *q; size_t k;
    if ((k = tok_stream_end(&q))) { if (r->serve) write_frame('T', q, k); else fwrite(q, 1, k, stdout); }
    if (!r->serve) { fputc('\n', stdout); fflush(stdout); }
    bo = stderr;
  } else for (int i = 0; i < ng; i++) printf("%d%c", out[i], i + 1 < ng ? ' ' : '\n');

  if (r->bench || r->serve) {
    double dec = ng > 1 && stt[1] > 0 ? (ng - 1) / stt[1] : 0;
    double pf_tps = stt[0] > 0 ? (r->serve ? Tu : T) / stt[0] : 0;
    int cnt[3] = {0}; for (int i = 0; i < m->n_layers; i++) cnt[m->L[i].type]++;
    double c = stt[2] > 0 ? stt[2] : 1;
    char jb[2048]; int jn = 0;
    jn += snprintf(jb + jn, sizeof jb - jn,
      "{\"engine\":\"m5\",\"tok_s\":%.6f,\"img_prep_s\":%.6f,\"img_hw\":[%d,%d],\"image_tokens\":%d,"
      "\"kernels\":\"%s\",\"threads\":%d,\"spec\":%d,\"prompt_tokens\":%d,",
      ttok, timg, iH, iW, intok, KS.name, g_threads, spec && m->has_mtp, T);
    if (r->serve) jn += snprintf(jb + jn, sizeof jb - jn, "\"cached_tokens\":%d,", cached);
    jn += snprintf(jb + jn, sizeof jb - jn,
      "\"gen_tokens\":%d,\"load_s\":%.3f,\"vision_s\":%.3f,\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.3f,"
      "\"decode_forward_calls\":%.0f,\"draft_accepted\":%.0f,\"prefill_s\":%.3f,\"gen_s\":%.3f,\"e2e_s\":%.3f,"
      "\"ms_per_call\":{\"mamba_layer\":%.3f,\"moe_layer\":%.3f,\"attn_layer\":%.3f,\"lm_head\":%.3f}}",
      ng, r->serve ? 0.0 : ec->tload, tvis, pf_tps, dec, stt[2], stt[3], stt[0], tgen, ttok + timg + tvis + tgen,
      cnt[0] ? g_prof[0] / c / cnt[0] * 1e3 : 0, cnt[1] ? g_prof[1] / c / cnt[1] * 1e3 : 0,
      cnt[2] ? g_prof[2] / c / cnt[2] * 1e3 : 0, g_prof[3] / c * 1e3);
    if (r->serve) write_frame('D', jb, (size_t)jn);
    else fprintf(bo, "%s\n", jb);
  }
  free(out); free(x); free(ipx); if (own_ids) free(ids);
  return 0;

fail:
  free(ptxt); free(ipx); if (own_ids) free(ids);
  return -1;
}

static int serve_loop(engine_ctx *ec, const req_t *def) {
  char *line = NULL; size_t cap = 0; ssize_t len;
  while ((len = getline(&line, &cap, stdin)) >= 0) {
    while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
    size_t s = 0; while (s < (size_t)len && (line[s] == ' ' || line[s] == '\t')) s++;
    if (s == (size_t)len) continue;
    jval *j = json_parse(line + s, (size_t)len - s);
    if (!j || j->t != J_OBJ) { json_free(j); err_out(1, "invalid JSON request"); continue; }
    jval *vp = json_get(j, "prompt"), *vs = json_get(j, "system"), *vi = json_get(j, "image");
    if (!vp || vp->t != J_STR) { json_free(j); err_out(1, "missing string field: prompt"); continue; }
    if (vs && vs->t != J_STR && vs->t != J_NULL) { json_free(j); err_out(1, "invalid system field"); continue; }
    if (vi && vi->t != J_STR && vi->t != J_NULL) { json_free(j); err_out(1, "invalid image field"); continue; }
    req_t r = *def;
    r.prompt = vp->str;
    r.system = (vs && vs->t == J_STR) ? vs->str : NULL;
    r.img = (vi && vi->t == J_STR && vi->str[0]) ? vi->str : NULL;
    r.think = (int)json_num(j, "think", def->think);
    double nn = json_num(j, "n", def->n); r.n = nn >= 1 ? nn < 1e9 ? (int)nn : 1000000000 : 0;
    r.temp = (float)json_num(j, "temp", def->temp);
    r.top_p = (float)json_num(j, "top_p", def->top_p);
    r.seed = (uint64_t)json_num(j, "seed", (double)def->seed);
    r.spec = (int)json_num(j, "spec", def->spec);
    r.serve = 1; r.bench = 1;
    run_request(ec, &r);
    json_free(j);
  }
  free(line);
  return 0;
}

int main(int argc, char **argv) {
  const char *mpath = NULL, *cfg = NULL, *pfile = NULL, *ids_s = NULL, *dump = NULL, *dumpp = NULL, *img = NULL, *kern = "neon";
  const char *prompt = NULL, *system = NULL, *hfdir = NULL, *ids_out = NULL, *dumpv = NULL;
  int think = 0, serve = 0, nocache = 0;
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
    else if (!strcmp(a, "--serve")) serve = 1; else if (!strcmp(a, "--no-cache")) nocache = 1;
    else usage();
  }
  if (!mpath || (serve && dumpp) || (!serve && !pfile && !ids_s && !plen && !prompt)) usage();
  pthread_t tokth; int tokth_on = 0;
  if (prompt || serve) { g_tokdir = find_hf_dir(mpath, hfdir); tokth_on = !pthread_create(&tokth, NULL, tok_open_thread, NULL); }
  if (!g_threads) { int nc = 0; size_t l = sizeof nc; sysctlbyname("hw.activecpu", &nc, &l, 0, 0); g_threads = nc > 0 ? nc : 8; }
  if (!strcmp(kern, "ref")) kernels_ref_init(); else if (!strcmp(kern, "neon")) kernels_neon_init();
  else if (!kernels_asm_init_variant(kern)) { fprintf(stderr, "asm kernels not linked, using neon\n"); kernels_neon_init(); }

  char bin[1024]; struct stat st;
  if (!stat(mpath, &st) && S_ISDIR(st.st_mode)) snprintf(bin, sizeof bin, "%s/model.bin", mpath); else snprintf(bin, sizeof bin, "%s", mpath);
  engine_ctx ec = {0}; ec.mpath = mpath; ec.hfdir = hfdir; ec.use_cache = serve && !nocache;
  pcache_init(&ec.cache);
  double t0 = now_s();
  model_load(&ec.m, bin, cfg);
  ec.tload = now_s() - t0;
  if (eos == -2) eos = 11;

  req_t r = {0};
  r.prompt = prompt; r.system = system; r.img = img; r.dump = dump; r.dumpp = dumpp; r.ids_out = ids_out; r.dumpv = dumpv;
  r.n = n; r.spec = spec; r.think = think; r.eos = eos; r.ih = ih; r.iw = iw;
  r.temp = temp; r.top_p = top_p; r.seed = seed; r.bench = bench; r.serve = serve;

  if (!serve) {
    if (img && is_encoded_image(img)) {
      const char *d = find_hf_dir(mpath, hfdir);
      if (!d || tok_img_open(d)) { fprintf(stderr, "no preprocessor_config.json (use --hf-dir)\n"); return 1; }
      double t = now_s(); r.ipx_pre = tok_image(img, &r.iH_pre, &r.iW_pre, &r.intok_pre, &r.prenorm_pre); r.timg_pre = now_s() - t;
      if (!r.ipx_pre) return 1;
    }
    int T = 0;
    if (prompt) {
      if (img && !r.ipx_pre) { fprintf(stderr, "--prompt with --image needs a PNG/JPEG/GIF/WebP file\n"); return 1; }
      double t = now_s(); r.ptxt_pre = tok_chat(system, prompt, r.intok_pre, think, &r.sys_end, &r.usr_end); r.ttok_pre = now_s() - t;
      T = (int)(strlen(r.ptxt_pre) - 6 * (size_t)r.intok_pre); r.T_bound = T;
    } else if (plen) {
      T = plen; r.ids_in = malloc(sizeof(int) * T); uint64_t rr = 12345;
      for (int i = 0; i < T; i++) { rr = rr * 6364136223846793005ull + 1442695040888963407ull; r.ids_in[i] = 1000 + (int)((rr >> 33) % 99000); }
      r.T_in = T;
    } else { r.ids_in = pfile ? read_ids(pfile, &T, 1) : read_ids(ids_s, &T, 0); r.T_in = T; }
    if (!ctx) ctx = T + n + 8;
  } else {
    if (!ctx) ctx = 32768;
  }

  ec.ctx = ctx;
  int kctx = serve ? ctx + 8 : ctx;
  { const char *b = getenv("NM5_BACKEND");
    if (b && !strcmp(b, "metal")) {
#ifdef HAVE_METAL
      if (metal_init(&ec.m, kctx)) { fprintf(stderr, "metal init failed\n"); return 1; }
      g_metal = 1; KS.name = "metal";
#else
      fprintf(stderr, "built without Metal (make METAL=1)\n"); return 1;
#endif
    } }
  ec.s = state_new(&ec.m, kctx);
  if (tokth_on) pthread_join(tokth, NULL);
  if ((prompt || serve) && g_tokrc) { fprintf(stderr, "no tokenizer.json (use --hf-dir)\n"); return 1; }

  int rc = serve ? serve_loop(&ec, &r) : (run_request(&ec, &r) ? 1 : 0);
  if (!serve) free(r.ids_in);
  pcache_free(&ec.cache); state_free(ec.s);
  return rc;
}
