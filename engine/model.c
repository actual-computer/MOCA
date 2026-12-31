// Model loading (mmap of D's packed layout) and the Nemotron-H forward pass.
#include "engine.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define DIE(...) do { fprintf(stderr, "error: " __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } while (0)

static char *slurp(const char *p, size_t *len) {
  FILE *f = fopen(p, "rb"); if (!f) return NULL;
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) { fclose(f); return NULL; }
  b[n] = 0; fclose(f); if (len) *len = n; return b;
}

// ---------------- tensor table ----------------
static int *htab; static int hcap;
static uint64_t hstr(const char *s) { uint64_t h = 1469598103934665603ull; while (*s) h = (h ^ (uint8_t)*s++) * 1099511628211ull; return h; }

tensor *model_find(model *m, const char *name) {
  for (int pass = 0; pass < 2; pass++) {
    char buf[512]; const char *q = name;
    if (pass) { snprintf(buf, sizeof buf, "language_model.%s", name); q = buf; }
    for (uint64_t h = hstr(q) & (hcap - 1);; h = (h + 1) & (hcap - 1)) {
      int i = htab[h]; if (i < 0) break;
      if (!strcmp(m->T[i].name, q)) return &m->T[i];
    }
  }
  return NULL;
}

static tensor *need(model *m, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static tensor *opt(model *m, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
#include <stdarg.h>
static tensor *vfind(model *m, int req, const char *fmt, va_list ap) {
  char n[512]; vsnprintf(n, sizeof n, fmt, ap);
  tensor *t = model_find(m, n);
  if (!t && req) DIE("missing tensor %s", n);
  return t;
}
static tensor *need(model *m, const char *fmt, ...) { va_list ap; va_start(ap, fmt); tensor *t = vfind(m, 1, fmt, ap); va_end(ap); return t; }
static tensor *opt(model *m, const char *fmt, ...) { va_list ap; va_start(ap, fmt); tensor *t = vfind(m, 0, fmt, ap); va_end(ap); return t; }

static tfmt parse_fmt(const char *s) {
  if (!strncmp(s, "nvfp4", 5)) return F_NVFP4;
  if (!strncmp(s, "f8", 2) || !strncmp(s, "fp8", 3)) return F_FP8;
  if (!strcmp(s, "bf16")) return F_BF16;
  if (!strcmp(s, "f32") || !strcmp(s, "float32")) return F_F32;
  return F_OTHER;
}

static void load_manifest(model *m, const char *bin) {
  int fd = open(bin, O_RDONLY); if (fd < 0) DIE("open %s", bin);
  struct stat st; fstat(fd, &st);
  m->map_bytes = st.st_size;
  m->map = mmap(NULL, m->map_bytes, PROT_READ, MAP_SHARED, fd, 0);
  if (m->map == MAP_FAILED) DIE("mmap");
  close(fd);
  // Prefault every 16 KiB page in parallel (page cache -> page table). Without it each decode step
  // soft-faults on the first touch of every newly routed expert (~1 s/token early in a run).
  if (getenv("NM5_PREFAULT")) {   // opt-in: harmful when the file is not fully in page cache
    const volatile uint8_t *b = m->map; size_t pg = 16384, np = (m->map_bytes + pg - 1) / pg, ch = 4096;
    par_for((np + ch - 1) / ch, ^(size_t c) {
      uint8_t acc = 0; size_t e = (c + 1) * ch < np ? (c + 1) * ch : np;
      for (size_t i = c * ch; i < e; i++) acc ^= b[i * pg];
      (void)acc;
    });
  }
  char mp[1024]; snprintf(mp, sizeof mp, "%s.manifest.json", bin);
  size_t len; char *txt = slurp(mp, &len); if (!txt) DIE("read %s", mp);
  jval *j = json_parse(txt, len); if (!j) DIE("parse manifest");
  jval *ts = json_get(j, "tensors");
  m->ntensors = ts->n; m->T = calloc(ts->n, sizeof(tensor));
  hcap = 1; while (hcap < ts->n * 2) hcap <<= 1;
  htab = malloc(sizeof(int) * hcap); memset(htab, -1, sizeof(int) * hcap);
  for (int i = 0; i < ts->n; i++) {
    jval *e = &ts->kids[i]; tensor *t = &m->T[i];
    t->name = json_get(e, "name")->str;
    t->fmt = parse_fmt(json_get(e, "fmt")->str);
    jval *sh = json_get(e, "shape"); t->ndim = sh->n;
    for (int d = 0; d < sh->n && d < 4; d++) t->shape[d] = (int64_t)sh->kids[d].num;
    size_t off = (size_t)json_num(e, "offset", 0); t->nbytes = (size_t)json_num(e, "nbytes", 0);
    if (off + t->nbytes > m->map_bytes) DIE("tensor %s out of range", t->name);
    t->data = m->map + off;
    t->scale = (float)json_num(e, "global_scale", json_num(e, "scale", 1.0));
    for (uint64_t h = hstr(t->name) & (hcap - 1);; h = (h + 1) & (hcap - 1))
      if (htab[h] < 0) { htab[h] = i; break; }
  }
  // fp8 per-tensor scales: prefer manifest "scale"; else a sibling "<base>.weight_scale" tensor.
  for (int i = 0; i < m->ntensors; i++) {
    tensor *t = &m->T[i];
    if (t->fmt != F_FP8 || strstr(t->name, "_scale")) continue;
    jval *e = &ts->kids[i];
    if (json_get(e, "scale") || json_get(e, "global_scale")) continue;
    char b[512]; size_t L = strlen(t->name);
    if (L > 7 && !strcmp(t->name + L - 7, ".weight")) {
      snprintf(b, sizeof b, "%.*s.weight_scale", (int)(L - 7), t->name);
      tensor *s = model_find(m, b);
      if (s && s->fmt == F_F32) t->scale = *(const float *)s->data;
      else fprintf(stderr, "warn: fp8 tensor %s has no scale (using 1.0)\n", t->name);
    }
  }
}

static void load_layer_common(model *m, layer *l, const char *pre) {
  l->norm = need(m, "%s.norm.weight", pre);
  if (l->type == L_MAMBA) {
    l->in_proj = need(m, "%s.mixer.in_proj.weight", pre); l->out_proj = need(m, "%s.mixer.out_proj.weight", pre);
    l->conv_w = need(m, "%s.mixer.conv1d.weight", pre); l->conv_b = opt(m, "%s.mixer.conv1d.bias", pre);
    l->A_log = need(m, "%s.mixer.A_log", pre); l->D = need(m, "%s.mixer.D", pre);
    l->dt_bias = need(m, "%s.mixer.dt_bias", pre); l->gnorm = need(m, "%s.mixer.norm.weight", pre);
    l->A = f32_copy(l->A_log); for (int h = 0; h < m->m_heads; h++) l->A[h] = -expf(l->A[h]);
    l->Dv = f32_copy(l->D); l->dtb = f32_copy(l->dt_bias); l->convw = f32_copy(l->conv_w);
    l->convb = l->conv_b ? f32_copy(l->conv_b) : calloc(m->conv_dim, 4); l->gnormw = f32_copy(l->gnorm);
  } else if (l->type == L_ATTN) {
    l->q = need(m, "%s.mixer.q_proj.weight", pre); l->k = need(m, "%s.mixer.k_proj.weight", pre);
    l->v = need(m, "%s.mixer.v_proj.weight", pre); l->o = need(m, "%s.mixer.o_proj.weight", pre);
  } else {
    l->gate = need(m, "%s.mixer.gate.weight", pre); l->gate_bias = need(m, "%s.mixer.gate.e_score_correction_bias", pre);
    l->gateb = f32_copy(l->gate_bias);
    l->fc1 = opt(m, "%s.mixer.fc1_latent_proj.weight", pre); l->fc2 = opt(m, "%s.mixer.fc2_latent_proj.weight", pre);
    l->sh_up = need(m, "%s.mixer.shared_experts.up_proj.weight", pre);
    l->sh_down = need(m, "%s.mixer.shared_experts.down_proj.weight", pre);
    l->ex_up = malloc(sizeof(tensor *) * m->n_experts); l->ex_down = malloc(sizeof(tensor *) * m->n_experts);
    for (int e = 0; e < m->n_experts; e++) {
      l->ex_up[e] = need(m, "%s.mixer.experts.%d.up_proj.weight", pre, e);
      l->ex_down[e] = need(m, "%s.mixer.experts.%d.down_proj.weight", pre, e);
    }
  }
}

static int ltype(const char *s) {
  if (!strcmp(s, "mamba") || !strcmp(s, "M")) return L_MAMBA;
  if (!strcmp(s, "attention") || !strcmp(s, "*")) return L_ATTN;
  if (!strcmp(s, "moe") || !strcmp(s, "E")) return L_MOE;
  DIE("unsupported block type %s", s);
}

int model_load(model *m, const char *bin, const char *cfgp) {
  memset(m, 0, sizeof *m);
  char def[1024];
  if (!cfgp) { snprintf(def, sizeof def, "%s", bin); char *sl = strrchr(def, '/'); snprintf(sl ? sl + 1 : def, 64, "config.json"); cfgp = def; }
  size_t len; char *txt = slurp(cfgp, &len); if (!txt) DIE("read config %s", cfgp);
  jval *root = json_parse(txt, len); if (!root) DIE("parse config");
  jval *c = json_get(root, "llm_config"); if (!c) c = root;
  m->H = json_num(c, "hidden_size", 0); m->vocab = json_num(c, "vocab_size", 0);
  m->n_heads = json_num(c, "num_attention_heads", 0); m->n_kv = json_num(c, "num_key_value_heads", 0);
  m->head_dim = json_num(c, "head_dim", m->H / m->n_heads);
  m->m_heads = json_num(c, "mamba_num_heads", 0); m->m_head_dim = json_num(c, "mamba_head_dim", 0);
  m->m_groups = json_num(c, "n_groups", 1); m->d_state = json_num(c, "ssm_state_size", 0);
  m->d_conv = json_num(c, "conv_kernel", 4);
  m->m_inner = m->m_heads * m->m_head_dim; m->conv_dim = m->m_inner + 2 * m->m_groups * m->d_state;
  m->in_proj_dim = m->m_inner + m->conv_dim + m->m_heads;
  m->n_experts = json_num(c, "n_routed_experts", 0); m->top_k = json_num(c, "num_experts_per_tok", 0);
  m->n_group = json_num(c, "n_group", 1); m->topk_group = json_num(c, "topk_group", 1);
  m->moe_inter = json_num(c, "moe_intermediate_size", 0); m->latent = json_num(c, "moe_latent_size", 0);
  m->sh_inter = json_num(c, "moe_shared_expert_intermediate_size", 0);
  m->eps = json_num(c, "layer_norm_epsilon", 1e-5); m->routed_scale = json_num(c, "routed_scaling_factor", 1);
  m->norm_topk = json_num(c, "norm_topk_prob", 1);
  jval *bt = json_get(c, "layers_block_type");
  if (!bt) DIE("config lacks layers_block_type");
  m->n_layers = bt->n; m->L = calloc(m->n_layers, sizeof(layer));
  if (m->n_group != 1) DIE("n_group>1 routing not implemented");

  load_manifest(m, bin);
  m->embed = need(m, "backbone.embeddings.weight"); m->norm_f = need(m, "backbone.norm_f.weight");
  m->lm_head = need(m, "lm_head.weight"); m->norm_fw = f32_copy(m->norm_f);
  for (int i = 0; i < m->n_layers; i++) {
    layer *l = &m->L[i]; l->type = ltype(bt->kids[i].str);
    if (l->type == L_ATTN) l->attn_idx = m->n_attn++;
    if (l->type == L_MAMBA) l->mamba_idx = m->n_mamba++;
    char pre[128]; snprintf(pre, sizeof pre, "backbone.layers.%d", i);
    load_layer_common(m, l, pre);
  }
  // MTP head (DeepSeek-V3/Megatron style; see ARCH.md)
  jval *mt = json_get(c, "mtp_layers_block_type");
  if (mt && opt(m, "mtp.layers.0.eh_proj.weight")) {
    m->has_mtp = 1;
    m->mtp_eh = need(m, "mtp.layers.0.eh_proj.weight"); m->mtp_enorm = need(m, "mtp.layers.0.enorm.weight");
    m->mtp_hnorm = need(m, "mtp.layers.0.hnorm.weight");
    for (int i = 0; i < mt->n && i < 2; i++) {
      m->mtp[i].type = ltype(mt->kids[i].str);
      char pre[64]; snprintf(pre, sizeof pre, "mtp.layers.%d", i); load_layer_common(m, &m->mtp[i], pre);
      tensor *f = opt(m, "mtp.layers.%d.final_layernorm.weight", i); if (f) m->mtp_fnorm = f;
    }
    if (!m->mtp_fnorm) DIE("mtp final_layernorm missing");
  }
  // vision
  jval *vc = json_get(root, "vision_config");
  if (vc && opt(m, "vision_model.radio_model.model.patch_generator.embedder.weight")) {
    m->has_vision = 1;
    m->v_layers = json_num(vc, "num_hidden_layers", 32); m->v_hidden = json_num(vc, "hidden_size", 1280);
    m->v_heads = json_num(vc, "num_attention_heads", 16); m->v_patch = json_num(vc, "patch_size", 16);
    m->v_prefix = json_num(vc, "num_cls_tokens", 3) + json_num(vc, "num_registers", 7);
    m->v_eps = json_num(vc, "layer_norm_eps", 1e-6); m->downsample = json_num(root, "downsample_ratio", 0.5);
    m->img_token = json_num(root, "img_context_token_id", 18);
    jval *mn = json_get(root, "norm_mean"), *sd = json_get(root, "norm_std");
    for (int i = 0; i < 3; i++) { m->norm_mean[i] = mn ? mn->kids[i].num : 0; m->norm_std[i] = sd ? sd->kids[i].num : 1; }
    const char *vp = "vision_model.radio_model.model";
    m->v_embed = need(m, "%s.patch_generator.embedder.weight", vp); m->v_pos = need(m, "%s.patch_generator.pos_embed", vp);
    m->v_cls = need(m, "%s.patch_generator.cls_token.token", vp);
    m->v_pos_side = (int)lround(sqrt((double)m->v_pos->shape[m->v_pos->ndim - 2]));
    m->v_fln_w = opt(m, "vision_projector.vision_final_layernorm.weight"); m->v_fln_b = opt(m, "vision_projector.vision_final_layernorm.bias");
    m->p_norm = need(m, "mlp1.0.weight"); m->p_l1 = need(m, "mlp1.1.weight"); m->p_l2 = need(m, "mlp1.3.weight");
    int V = m->v_layers;
#define VA(f) m->f = malloc(sizeof(tensor *) * V)
    VA(v_qkv_w); VA(v_qkv_b); VA(v_proj_w); VA(v_proj_b); VA(v_fc1_w); VA(v_fc1_b); VA(v_fc2_w); VA(v_fc2_b);
    VA(v_n1w); VA(v_n1b); VA(v_n2w); VA(v_n2b);
    for (int i = 0; i < V; i++) {
      m->v_qkv_w[i] = need(m, "%s.blocks.%d.attn.qkv.weight", vp, i); m->v_qkv_b[i] = need(m, "%s.blocks.%d.attn.qkv.bias", vp, i);
      m->v_proj_w[i] = need(m, "%s.blocks.%d.attn.proj.weight", vp, i); m->v_proj_b[i] = need(m, "%s.blocks.%d.attn.proj.bias", vp, i);
      m->v_fc1_w[i] = need(m, "%s.blocks.%d.mlp.fc1.weight", vp, i); m->v_fc1_b[i] = need(m, "%s.blocks.%d.mlp.fc1.bias", vp, i);
      m->v_fc2_w[i] = need(m, "%s.blocks.%d.mlp.fc2.weight", vp, i); m->v_fc2_b[i] = need(m, "%s.blocks.%d.mlp.fc2.bias", vp, i);
      m->v_n1w[i] = need(m, "%s.blocks.%d.norm1.weight", vp, i); m->v_n1b[i] = need(m, "%s.blocks.%d.norm1.bias", vp, i);
      m->v_n2w[i] = need(m, "%s.blocks.%d.norm2.weight", vp, i); m->v_n2b[i] = need(m, "%s.blocks.%d.norm2.bias", vp, i);
    }
    m->v_mlp = (int)m->v_fc1_w[0]->shape[0];
  }
  return 0;
}

// ---------------- state ----------------
size_t state_bytes(const model *m, int ctx) {
  size_t kv = (size_t)m->n_attn * m->n_kv * ctx * m->head_dim * 2;
  size_t ssm = (size_t)m->n_mamba * m->m_heads * m->m_head_dim * m->d_state * 2;   // + checkpoint
  size_t conv = (size_t)m->n_mamba * (m->d_conv - 1) * m->conv_dim * 2;
  size_t mkv = m->has_mtp ? (size_t)m->n_kv * ctx * m->head_dim * 2 : 0;
  return (kv + ssm + conv + mkv) * sizeof(float);
}

extern int g_metal;

state *state_new(const model *m, int ctx) {
  state *s = calloc(1, sizeof *s); s->max_ctx = ctx;
  s->ssm = calloc((size_t)m->n_mamba * m->m_heads * m->m_head_dim * m->d_state, 4);
  s->conv = calloc((size_t)m->n_mamba * (m->d_conv - 1) * m->conv_dim, 4);
  if (!g_metal) {
    size_t kv = (size_t)m->n_attn * m->n_kv * ctx * m->head_dim;
    s->k = calloc(kv, 4); s->v = calloc(kv, 4);
    if (m->has_mtp) { s->mk = calloc((size_t)m->n_kv * ctx * m->head_dim, 4); s->mv = calloc((size_t)m->n_kv * ctx * m->head_dim, 4); }
  }
  return s;
}

void state_free(state *s) {
  if (!s) return;
  free(s->k); free(s->v); free(s->ssm); free(s->conv); free(s->mk); free(s->mv); free(s);
}

void state_reset(const model *m, state *s) {
  s->pos = 0; s->mpos = 0;
  memset(s->ssm, 0, (size_t)m->n_mamba * m->m_heads * m->m_head_dim * m->d_state * 4);
  memset(s->conv, 0, (size_t)m->n_mamba * (m->d_conv - 1) * m->conv_dim * 4);
}

// ---------------- mixers ----------------
static inline float silu(float x) { return x / (1.f + expf(-x)); }
static inline float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }

// Mamba2 checkpointing for speculative decode: if g_ckpt_t >= 0, the SSM+conv state after
// processing token g_ckpt_t of the current forward call is copied into ck_ssm/ck_conv.
int g_ckpt_t = -1; float *g_ck_ssm, *g_ck_conv;

static void mamba(model *m, state *s, layer *l, const float *xn, int T, float *out) {
  int CD = m->conv_dim, MI = m->m_inner, NH = m->m_heads, HD = m->m_head_dim, NS = m->d_state, KC = m->d_conv;
  int G = m->m_groups, hpg = NH / G;
  float *proj = malloc((size_t)T * m->in_proj_dim * 4);
  linear(l->in_proj, xn, T, proj);
  float *xc = malloc((size_t)T * CD * 4);
  float *cst = s->conv + (size_t)l->mamba_idx * (KC - 1) * CD;
  size_t ssm_sz = (size_t)NH * HD * NS;
  float *ssm = s->ssm + (size_t)l->mamba_idx * ssm_sz;
  int ck = g_ckpt_t;
  // causal depthwise conv + silu, parallel over channel blocks
  par_for((CD + 255) / 256, ^(size_t blk) {
    int c0 = (int)blk * 256, c1 = c0 + 256 > CD ? CD : c0 + 256;
    for (int c = c0; c < c1; c++) {
      float win[8]; for (int j = 0; j < KC - 1; j++) win[j] = cst[(size_t)j * CD + c];
      const float *w = l->convw + (size_t)c * KC;
      for (int t = 0; t < T; t++) {
        win[KC - 1] = proj[(size_t)t * m->in_proj_dim + MI + c];
        float a = l->convb[c]; for (int j = 0; j < KC; j++) a += w[j] * win[j];
        xc[(size_t)t * CD + c] = silu(a);
        for (int j = 0; j < KC - 1; j++) win[j] = win[j + 1];
        if (t == ck) for (int j = 0; j < KC - 1; j++) g_ck_conv[((size_t)l->mamba_idx * (KC - 1) + j) * CD + c] = win[j];
      }
      for (int j = 0; j < KC - 1; j++) cst[(size_t)j * CD + c] = win[j];
    }
  });
  float *y = malloc((size_t)T * MI * 4);
  par_for(NH, ^(size_t h) {
    int g = (int)h / hpg;
    float *st = ssm + h * HD * NS;
    for (int t = 0; t < T; t++) {
      const float *xt = xc + (size_t)t * CD, *x = xt + h * HD, *B = xt + MI + g * NS, *C = xt + MI + G * NS + g * NS;
      float dt = softplus(proj[(size_t)t * m->in_proj_dim + MI + CD + h] + l->dtb[h]);
      float dA = expf(dt * l->A[h]);
      float *yo = y + (size_t)t * MI + h * HD;
      for (int p = 0; p < HD; p++) {
        float *sp = st + p * NS, dx = dt * x[p], acc = 0;
        for (int n = 0; n < NS; n++) { sp[n] = sp[n] * dA + dx * B[n]; acc += sp[n] * C[n]; }
        yo[p] = acc + l->Dv[h] * x[p];
      }
      if (t == ck) memcpy(g_ck_ssm + (size_t)l->mamba_idx * ssm_sz + h * HD * NS, st, (size_t)HD * NS * 4);
    }
  });
  // gated grouped RMSNorm: y*silu(z), norm per group of MI/G
  int gs = MI / G;
  for (int t = 0; t < T; t++) {
    float *yt = y + (size_t)t * MI; const float *z = proj + (size_t)t * m->in_proj_dim;
    for (int i = 0; i < MI; i++) yt[i] *= silu(z[i]);
    for (int g = 0; g < G; g++) rmsnorm(yt + g * gs, yt + g * gs, l->gnormw + g * gs, gs, m->eps);
  }
  linear(l->out_proj, y, T, out);
  free(proj); free(xc); free(y);
}

static void attention(model *m, float *K, float *V, int max_ctx, int pos, layer *l, const float *xn, int T, float *out) {
  int NH = m->n_heads, NK = m->n_kv, D = m->head_dim, rep = NH / NK;
  float *q = malloc((size_t)T * NH * D * 4), *k = malloc((size_t)T * NK * D * 4), *v = malloc((size_t)T * NK * D * 4);
  linear(l->q, xn, T, q); linear(l->k, xn, T, k); linear(l->v, xn, T, v);
  if (pos + T > max_ctx) DIE("context overflow (%d)", max_ctx);
  for (int t = 0; t < T; t++)
    for (int h = 0; h < NK; h++) {
      memcpy(K + ((size_t)h * max_ctx + pos + t) * D, k + ((size_t)t * NK + h) * D, D * 4);
      memcpy(V + ((size_t)h * max_ctx + pos + t) * D, v + ((size_t)t * NK + h) * D, D * 4);
    }
  float *o = malloc((size_t)T * NH * D * 4); float sc = 1.f / sqrtf((float)D);
  par_for((size_t)NH * T, ^(size_t job) {
    int h = (int)(job % NH), t = (int)(job / NH), kh = h / rep, n = pos + t + 1;
    const float *qv = q + ((size_t)t * NH + h) * D;
    const float *Kh = K + (size_t)kh * max_ctx * D, *Vh = V + (size_t)kh * max_ctx * D;
    float *sco = malloc((size_t)n * 4), mx = -INFINITY;
    for (int j = 0; j < n; j++) { float a = 0; const float *kv = Kh + (size_t)j * D; for (int d = 0; d < D; d++) a += qv[d] * kv[d]; sco[j] = a * sc; if (sco[j] > mx) mx = sco[j]; }
    float sum = 0; for (int j = 0; j < n; j++) { sco[j] = expf(sco[j] - mx); sum += sco[j]; }
    float *ov = o + ((size_t)t * NH + h) * D; memset(ov, 0, D * 4);
    for (int j = 0; j < n; j++) { float p = sco[j] / sum; const float *vv = Vh + (size_t)j * D; for (int d = 0; d < D; d++) ov[d] += p * vv[d]; }
    free(sco);
  });
  linear(l->o, o, T, out);
  free(q); free(k); free(v); free(o);
}

static void moe(model *m, layer *l, const float *xn, int T, float *out) {
  int E = m->n_experts, K = m->top_k, H = m->H, LT = l->fc1 ? m->latent : H, I = m->moe_inter;
  int *idx = malloc(sizeof(int) * T * K); float *wt = malloc(sizeof(float) * T * K);
  float *logit = malloc((size_t)T * E * 4);
  linear(l->gate, xn, T, logit);   // router: bf16 weights, fp32 accumulate
  par_for(T, ^(size_t t) {
    float *lg = logit + t * E;
    for (int e = 0; e < E; e++) lg[e] = 1.f / (1.f + expf(-lg[e]));
    int *id = idx + t * K; float *ww = wt + t * K;
    for (int k = 0; k < K; k++) {  // top-k by score+bias (selection order irrelevant)
      int best = -1; float bv = -INFINITY;
      for (int e = 0; e < E; e++) {
        int used = 0; for (int q = 0; q < k; q++) if (id[q] == e) { used = 1; break; }
        float v = lg[e] + l->gateb[e]; if (!used && v > bv) { bv = v; best = e; }
      }
      id[k] = best; ww[k] = lg[best];
    }
    float s = 0; for (int k = 0; k < K; k++) s += ww[k];
    for (int k = 0; k < K; k++) ww[k] = (m->norm_topk ? ww[k] / (s + 1e-20f) : ww[k]) * m->routed_scale;
  });
  float *lat = malloc((size_t)T * LT * 4);
  if (l->fc1) linear(l->fc1, xn, T, lat); else memcpy(lat, xn, (size_t)T * H * 4);
  // group tokens by expert
  int *cnt = calloc(E, sizeof(int)), *start = malloc(sizeof(int) * (E + 1)), *slot = malloc(sizeof(int) * T * K);
  for (int i = 0; i < T * K; i++) cnt[idx[i]]++;
  start[0] = 0; for (int e = 0; e < E; e++) start[e + 1] = start[e] + cnt[e];
  int *fill = calloc(E, sizeof(int)); for (int i = 0; i < T * K; i++) { int e = idx[i]; slot[start[e] + fill[e]++] = i; }
  int nact = 0; int *act = malloc(sizeof(int) * E); for (int e = 0; e < E; e++) if (cnt[e]) act[nact++] = e;
  float *res = malloc((size_t)T * K * LT * 4);  // per (token,k) expert output
  // Two phases, each split into (expert x row-chunk) jobs so all cores stay busy even when the
  // number of active experts (22 at decode) is not a multiple of the core count.
  size_t *xoff = malloc(sizeof(size_t) * (nact + 1)); xoff[0] = 0;
  for (int a = 0; a < nact; a++) xoff[a + 1] = xoff[a] + cnt[act[a]];
  float *xin = malloc(xoff[nact] * LT * 4), *hb = malloc(xoff[nact] * I * 4), *yo = malloc(xoff[nact] * LT * 4);
  for (int a = 0; a < nact; a++) { int e = act[a];
    for (int r = 0; r < cnt[e]; r++) memcpy(xin + (xoff[a] + r) * LT, lat + (size_t)(slot[start[e] + r] / K) * LT, LT * 4); }
  int cu = I >= 1024 ? 4 : 1, cd = LT >= 512 ? 2 : 1;   // chunks per expert (multiples of 16 rows)
  int ru = (I / cu + 15) / 16 * 16, rd = (LT / cd + 15) / 16 * 16;
  par_for((size_t)nact * cu, ^(size_t job) {
    int a = (int)(job / cu), c = (int)(job % cu), e = act[a], n = cnt[e];
    int n0 = c * ru, n1 = n0 + ru > I ? I : n0 + ru; if (n0 >= n1) return;
    const tensor *W = l->ex_up[e]; float *h = hb + xoff[a] * I;
    kernel_for(W)(W->data, I, LT, W->scale, xin + xoff[a] * LT, n, h, I, n0, n1);
    for (int r = 0; r < n; r++) for (int i = n0; i < n1; i++) { float v = h[(size_t)r * I + i]; v = v > 0 ? v : 0; h[(size_t)r * I + i] = v * v; }
  });
  par_for((size_t)nact * cd, ^(size_t job) {
    int a = (int)(job / cd), c = (int)(job % cd), e = act[a], n = cnt[e];
    int n0 = c * rd, n1 = n0 + rd > LT ? LT : n0 + rd; if (n0 >= n1) return;
    const tensor *W = l->ex_down[e];
    kernel_for(W)(W->data, LT, I, W->scale, hb + xoff[a] * I, n, yo + xoff[a] * LT, LT, n0, n1);
  });
  for (int a = 0; a < nact; a++) { int e = act[a];
    for (int r = 0; r < cnt[e]; r++) { int s = slot[start[e] + r]; float w = wt[s]; float *d = res + (size_t)s * LT, *src = yo + (xoff[a] + r) * LT; for (int i = 0; i < LT; i++) d[i] = src[i] * w; } }
  free(xoff); free(xin); free(hb); free(yo);
  for (int t = 0; t < T; t++) {
    float *d = lat + (size_t)t * LT; memset(d, 0, LT * 4);
    for (int k = 0; k < K; k++) { const float *s = res + ((size_t)t * K + k) * LT; for (int i = 0; i < LT; i++) d[i] += s[i]; }
  }
  if (l->fc2) linear(l->fc2, lat, T, out); else memcpy(out, lat, (size_t)T * H * 4);
  float *sh = malloc((size_t)T * m->sh_inter * 4), *so = malloc((size_t)T * H * 4);
  linear(l->sh_up, xn, T, sh);
  for (size_t i = 0; i < (size_t)T * m->sh_inter; i++) { float a = sh[i] > 0 ? sh[i] : 0; sh[i] = a * a; }
  linear(l->sh_down, sh, T, so);
  for (size_t i = 0; i < (size_t)T * H; i++) out[i] += so[i];
  free(idx); free(wt); free(logit); free(lat); free(cnt); free(start); free(slot); free(fill); free(act); free(res); free(sh); free(so);
}

static void block(model *m, state *s, layer *l, float *x, int T, int is_mtp) {
  int H = m->H; float *xn = malloc((size_t)T * H * 4), *o = malloc((size_t)T * H * 4);
  if (!l->normw) l->normw = f32_copy(l->norm);
  const float *nw = l->normw;
  for (int t = 0; t < T; t++) rmsnorm(xn + (size_t)t * H, x + (size_t)t * H, nw, H, m->eps);
  if (l->type == L_MAMBA) mamba(m, s, l, xn, T, o);
  else if (l->type == L_ATTN) {
    if (is_mtp) attention(m, s->mk, s->mv, s->max_ctx, s->mpos, l, xn, T, o);
    else { size_t off = (size_t)l->attn_idx * m->n_kv * s->max_ctx * m->head_dim; attention(m, s->k + off, s->v + off, s->max_ctx, s->pos, l, xn, T, o); }
  } else moe(m, l, xn, T, o);
  for (size_t i = 0; i < (size_t)T * H; i++) x[i] += o[i];
  free(xn); free(o);
}

void embed_tokens(model *m, const int *ids, int T, float *x) {
  for (int t = 0; t < T; t++) {
    const uint16_t *r = (const uint16_t *)m->embed->data + (size_t)ids[t] * m->H;
    for (int i = 0; i < m->H; i++) x[(size_t)t * m->H + i] = bf16f(r[i]);
  }
}

static void head_with_norm(model *m, const float *hid, const float *nw, int T, float *logits) {
  float *xn = malloc((size_t)T * m->H * 4);
  for (int t = 0; t < T; t++) rmsnorm(xn + (size_t)t * m->H, hid + (size_t)t * m->H, nw, m->H, m->eps);
  linear(m->lm_head, xn, T, logits); free(xn);
}
void lm_head(model *m, const float *hid, int T, float *logits) { head_with_norm(m, hid, m->norm_fw, T, logits); }

double g_prof[4]; int g_prof_on;   // seconds per layer type (+ [3] = lm_head) when g_prof_on
int g_metal;
void metal_forward(model *m, const float *x, int T, int pos, float *hid, float *logits, int nlogits);
void forward(model *m, state *s, float *x, int T, float *hid_out, float *logits, int nlogits) {
  if (g_metal) {   // GPU backend: T-row chunks with multi-row kernels (metal_fwd.c)
    double t0 = now_s();
    metal_forward(m, x, T, s->pos, hid_out, logits, logits ? nlogits : 0);
    s->pos += T; if (g_prof_on) g_prof[0] += now_s() - t0;
    return;
  }
  for (int i = 0; i < m->n_layers; i++) {
    double t0 = g_prof_on ? now_s() : 0;
    block(m, s, &m->L[i], x, T, 0);
    if (g_prof_on) g_prof[m->L[i].type] += now_s() - t0;
  }
  s->pos += T;
  if (hid_out) memcpy(hid_out, x, (size_t)T * m->H * 4);
  double t0 = g_prof_on ? now_s() : 0;
  if (logits && nlogits > 0) lm_head(m, x + (size_t)(T - nlogits) * m->H, nlogits, logits);
  if (g_prof_on) g_prof[3] += now_s() - t0;
}

// MTP: rows t: concat(enorm(emb(tok[t])), hnorm(hid[t])) -> eh_proj -> attn block -> moe block -> final norm -> lm_head.
void mtp_forward(model *m, state *s, const float *hid, const int *tok, int T, float *hid_out, float *logits) {
  int H = m->H; float *e = malloc((size_t)T * H * 4), *cat = malloc((size_t)T * 2 * H * 4), *x = malloc((size_t)T * H * 4);
  float *en = f32_copy(m->mtp_enorm), *hn = f32_copy(m->mtp_hnorm), *fn = f32_copy(m->mtp_fnorm);
  embed_tokens(m, tok, T, e);
  // Variants for verifying against real acceptance: NM5_MTP_ORDER=he puts hnorm(h) first;
  // The MTP head takes norm_f(h) (post final norm): measured on real weights, p00 64 tok: emb-first +
  // norm_f(h) accepts 20/21 drafts; emb-first + raw h 10/31; h-first 0/41. NM5_MTP_HID=raw for the old input.
  static int swap = -1, nf = -1;
  if (swap < 0) { const char *v = getenv("NM5_MTP_ORDER"); swap = v && !strcmp(v, "he"); v = getenv("NM5_MTP_HID"); nf = !(v && !strcmp(v, "raw")); }
  float *hb = malloc((size_t)H * 4);
  for (int t = 0; t < T; t++) {
    const float *h = hid + (size_t)t * H;
    if (nf) { rmsnorm(hb, h, m->norm_fw, H, m->eps); h = hb; }
    rmsnorm(cat + (size_t)t * 2 * H + (swap ? H : 0), e + (size_t)t * H, en, H, m->eps);
    rmsnorm(cat + (size_t)t * 2 * H + (swap ? 0 : H), h, hn, H, m->eps);
  }
  free(hb);
  linear(m->mtp_eh, cat, T, x);
  for (int i = 0; i < 2; i++) block(m, s, &m->mtp[i], x, T, 1);
  s->mpos += T;
  if (hid_out) memcpy(hid_out, x + (size_t)(T - 1) * H, H * 4);
  if (logits) head_with_norm(m, x + (size_t)(T - 1) * H, fn, 1, logits);
  free(e); free(cat); free(x); free(en); free(hn); free(fn);
}
void mtp_step(model *m, state *s, const float *hid, int tok, float *hid_out, float *logits) { mtp_forward(m, s, hid, &tok, 1, hid_out, logits); }
