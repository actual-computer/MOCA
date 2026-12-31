// RADIO ViT-H/16 vision tower + pixel-shuffle + mlp1 projector (prefill-only, BF16 weights).
// Mirrors transformers' RadioModel and NemotronH_Omni VisionProjector (ps_version v2). See ARCH.md.
#include "engine.h"
#include <math.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#ifdef HAVE_METAL
#include "../metal/nm5_metal.h"
#include "../metal/nm5_vis.h"
#include <sys/time.h>
int metal_wrap_once(model *m);
static double vnow(void) { struct timeval t; gettimeofday(&t, NULL); return t.tv_sec + t.tv_usec * 1e-6; }

// One ViT block (pre-LN attention + MLP, residual in x[T,C]) encoded on the GPU's serial vision encoder. Entry point
// for offloading or splitting single blocks (e.g. ANE): v = that block's fp32 params (n1w n1b qkv_b proj_b n2w n2b fc1_b fc2_b).
typedef struct { float *xn, *qkv, *Qb, *Kb, *Vb, *S, *Oh, *att, *hb, *tmp; uint16_t *Ph, *hbh; } vis_bufs;
static void vis_block_gpu(model *m, int L, int T, const float *v, float *x, const vis_bufs *b, int hm, int ha) {
  int C = m->v_hidden, NH = m->v_heads, MLP = m->v_mlp;
  const float *n1w = v, *n1b = v + C, *qb = v + 2 * C, *pb = v + 5 * C, *n2w = v + 6 * C, *n2b = v + 7 * C, *b1 = v + 8 * C, *b2 = v + 8 * C + MLP;
  nm5_vis_norm(x, n1w, n1b, b->xn, hm & 1, T, C, 0, m->v_eps);
  nm5_vis_gemm(b->xn, hm & 1, T, C, m->v_qkv_w[L]->data, 3 * C, b->qkv);
  nm5_vis_set_layer(L);
  if (!getenv("NM5_VIS_SKIPATT")) nm5_vis_attn(b->qkv, qb, T, C, NH, ha, ha, b->Qb, b->Kb, b->Vb, b->S, b->Ph, b->Oh, b->att);
  nm5_vis_gemm(b->att, 0, T, C, m->v_proj_w[L]->data, C, b->tmp);
  nm5_vis_bias_act(b->tmp, pb, x, NULL, T, C, 0);
  nm5_vis_norm(x, n2w, n2b, b->xn, (hm >> 1) & 1, T, C, 0, m->v_eps);
  nm5_vis_gemm(b->xn, (hm >> 1) & 1, T, C, m->v_fc1_w[L]->data, MLP, b->hb);
  nm5_vis_bias_act(b->hb, b1, NULL, hm & 4 ? b->hbh : NULL, T, MLP, 1);
  nm5_vis_gemm(hm & 4 ? (void *)b->hbh : (void *)b->hb, (hm >> 2) & 1, T, MLP, m->v_fc2_w[L]->data, C, b->tmp);
  nm5_vis_bias_act(b->tmp, b2, x, NULL, T, C, 0);
}

// GPU tower (metal/vis.metal): x0 [T,C] holds cls/register rows and the position embedding of the patch rows.
// NM5_VIS_PREC=h: half GEMM inputs (qkv/fc1/fc2) and half attention; default f32 activations (parity ~1e-6).
static int vision_metal(model *m, const float *patches, const float *x0, int rows, int cols, float *out) {
  static float *vec; static int vec_L;          // fp32 small params, cached per model
  static float *x, *xn, *qkv, *Qb, *Kb, *Vb, *S, *Oh, *att, *hb, *tmp, *ps, *ph, *po, *pat; static uint16_t *Ph, *hbh; static size_t capT;
  int P = m->v_patch, C = m->v_hidden, NH = m->v_heads, pre = m->v_prefix, MLP = m->v_mlp, NL = m->v_layers;
  int npt = rows * cols, T = pre + npt, PD = 3 * P * P, C4 = 4 * C, nout = npt / 4;
  int PH = (int)m->p_l1->shape[0], HO = (int)m->p_l2->shape[0];
  const char *pr = getenv("NM5_VIS_PREC"); int hp = pr && pr[0] == 'h', ha = pr && (pr[0] == 'h' || pr[0] == 'a');
  if (pr && pr[0] == 'g') hp = 1;   // g: half GEMM inputs only; a: half attention only; h: both
  int hm = hp ? 7 : 0; if (getenv("NM5_VIS_HMASK")) hm = atoi(getenv("NM5_VIS_HMASK"));   // bit0 qkv, bit1 fc1, bit2 fc2 half inputs
  if (metal_wrap_once(m) || nm5_vis_init()) return -1;
  if (!vec || vec_L != NL) {
    size_t per = 6 * (size_t)C + 3 * C + MLP, n = (size_t)NL * per + 2 * C + C4 + (MLP > C4 ? MLP : C4) + PH + HO;
    vec = nm5_mtl_alloc(n * 4); vec_L = NL; float *v = vec;
    tensor *const *L1[8] = {m->v_n1w, m->v_n1b, m->v_qkv_b, m->v_proj_b, m->v_n2w, m->v_n2b, m->v_fc1_b, m->v_fc2_b};
    int len[8] = {C, C, 3 * C, C, C, C, MLP, C};
    for (int L = 0; L < NL; L++) for (int j = 0; j < 8; j++) { to_f32(L1[j][L], v); v += len[j]; }
    if (m->v_fln_w) { to_f32(m->v_fln_w, v); to_f32(m->v_fln_b, v + C); }
    v += 2 * C; to_f32(m->p_norm, v);   // then zeros (bias for no-bias linears)
  }
  if ((size_t)T > capT) {
    size_t t = 1024; while (t < (size_t)T) t *= 2;   // never freed: grow by doubling
    capT = t;
    x = nm5_mtl_alloc(t * C * 4); xn = nm5_mtl_alloc(t * C * 4); qkv = nm5_mtl_alloc(t * 3 * C * 4);
    Qb = nm5_mtl_alloc(t * C * 4); Kb = nm5_mtl_alloc(t * C * 4); Vb = nm5_mtl_alloc(t * C * 4);
    S = NULL; Ph = NULL;   // full score matrices only for the unfused attention (half or NM5_VIS_NOFLASH)
    Oh = nm5_mtl_alloc(t * C * 4); att = nm5_mtl_alloc(t * C * 4); hb = nm5_mtl_alloc(t * MLP * 4); hbh = nm5_mtl_alloc(t * MLP * 2);
    tmp = nm5_mtl_alloc(t * C * 4); pat = nm5_mtl_alloc(t * PD * 4);
    ps = nm5_mtl_alloc(t / 4 * C4 * 4 + 4096); ph = nm5_mtl_alloc(t / 4 * PH * 4 + 4096); po = nm5_mtl_alloc(t / 4 * HO * 4 + 4096);
  }
  static size_t capS;
  if ((ha || getenv("NM5_VIS_NOFLASH")) && (size_t)T > capS) {
    capS = T; S = nm5_mtl_alloc((size_t)NH * T * T * 4); Ph = nm5_mtl_alloc((size_t)NH * T * T * 2);
  }
  size_t per = 6 * (size_t)C + 3 * C + MLP;
  float *fln = vec + (size_t)NL * per, *pnw = fln + 2 * C, *zero = pnw + C4;
  memcpy(x, x0, (size_t)T * C * 4); memcpy(pat, patches, (size_t)npt * PD * 4);
  double t0 = vnow(), gpu = 0;
  nm5_vis_begin();
  nm5_vis_gemm(pat, 0, npt, PD, m->v_embed->data, C, tmp);
  nm5_vis_bias_act(tmp, zero, x + (size_t)pre * C, NULL, npt, C, 0);
  for (int L = 0; L < NL; L++) {
    float *v = vec + (size_t)L * per;
    vis_block_gpu(m, L, T, v, x, &(vis_bufs){xn, qkv, Qb, Kb, Vb, S, Oh, att, hb, tmp, Ph, hbh}, hm, ha);
    if (L % 8 == 7) nm5_vis_flush();
  }
  float *f = x + (size_t)pre * C;
  if (m->v_fln_w) nm5_vis_norm(f, fln, fln + C, f, 0, npt, C, 0, m->v_eps);
  nm5_vis_shuffle(f, ps, rows, cols, C);
  nm5_vis_norm(ps, pnw, NULL, ps, 0, nout, C4, 1, 1e-5f);
  nm5_vis_gemm(ps, 0, nout, C4, m->p_l1->data, PH, ph);
  nm5_vis_bias_act(ph, zero, NULL, NULL, nout, PH, 2);
  nm5_vis_gemm(ph, 0, nout, PH, m->p_l2->data, HO, po);
  gpu = nm5_vis_end();
  memcpy(out, po, (size_t)nout * HO * 4);
  if (getenv("NM5_DBG")) fprintf(stderr, "vision metal: T=%d %.1f ms wall (last cb %.1f ms GPU), prec %s\n", T, (vnow() - t0) * 1e3, gpu, hp ? "half" : "f32");
  return nout;
}
#endif

static void layernorm(float *y, const float *x, const float *w, const float *b, int n, float eps) {
  double mu = 0, var = 0;
  for (int i = 0; i < n; i++) mu += x[i];
  mu /= n;
  for (int i = 0; i < n; i++) { double d = x[i] - mu; var += d * d; }
  float r = 1.f / sqrtf((float)(var / n) + eps);
  for (int i = 0; i < n; i++) y[i] = (float)(x[i] - mu) * r * w[i] + b[i];
}

static void add_bias(float *y, const float *b, int T, int N) {
  for (int t = 0; t < T; t++) for (int i = 0; i < N; i++) y[(size_t)t * N + i] += b[i];
}

// torch F.interpolate(mode=bilinear, align_corners=False) on [C, ih, iw] -> [C, oh, ow] (channel-last here)
static void bilinear(const float *in, int ih, int iw, int C, float *out, int oh, int ow) {
  for (int y = 0; y < oh; y++) {
    float sy = ((float)y + 0.5f) * ih / oh - 0.5f; if (sy < 0) sy = 0;
    int y0 = (int)sy, y1 = y0 + 1 < ih ? y0 + 1 : ih - 1; float ly = sy - y0;
    for (int x = 0; x < ow; x++) {
      float sx = ((float)x + 0.5f) * iw / ow - 0.5f; if (sx < 0) sx = 0;
      int x0 = (int)sx, x1 = x0 + 1 < iw ? x0 + 1 : iw - 1; float lx = sx - x0;
      const float *a = in + ((size_t)y0 * iw + x0) * C, *b = in + ((size_t)y0 * iw + x1) * C;
      const float *c = in + ((size_t)y1 * iw + x0) * C, *d = in + ((size_t)y1 * iw + x1) * C;
      float *o = out + ((size_t)y * ow + x) * C;
      for (int k = 0; k < C; k++)
        o[k] = (1 - ly) * ((1 - lx) * a[k] + lx * b[k]) + ly * ((1 - lx) * c[k] + lx * d[k]);
    }
  }
}

int vision_encode(model *m, const float *pix, int Hp, int Wp, float *out) { return vision_encode_ex(m, pix, Hp, Wp, 0, out); }

// prenorm=1: pix is already normalized ((x/255 - mean) / std, CHW, e.g. from libtoks_img), so only patchify here.
int vision_encode_ex(model *m, const float *pix, int Hp, int Wp, int prenorm, float *out) {
  if (!m->has_vision) return -1;
  int P = m->v_patch, C = m->v_hidden, NHd = m->v_heads, hd = C / NHd, rows = Hp / P, cols = Wp / P;
  if (rows % 2 || cols % 2 || rows * P != Hp || cols * P != Wp) return -2;
  int npt = rows * cols, pre = m->v_prefix, T = pre + npt, PD = 3 * P * P, MLP = m->v_mlp;
  float *x = malloc((size_t)T * C * 4), *patches = malloc((size_t)npt * PD * 4);
  // normalize + patchify: feature order (c, py, px)
  for (int r = 0; r < rows; r++)
    for (int c = 0; c < cols; c++) {
      float *pp = patches + ((size_t)r * cols + c) * PD;
      for (int ch = 0; ch < 3; ch++)
        for (int py = 0; py < P; py++)
          for (int px = 0; px < P; px++) {
            float v = pix[((size_t)ch * Hp + r * P + py) * Wp + c * P + px];
            pp[(ch * P + py) * P + px] = prenorm ? v : (v - m->norm_mean[ch]) / m->norm_std[ch];
          }
    }
#ifdef HAVE_METAL
  extern int g_metal; const char *vb = getenv("NM5_VISION");
  const char *bk = getenv("NM5_BACKEND");
  int use_gpu = (vb ? !strcmp(vb, "metal") : (g_metal || (bk && !strcmp(bk, "metal")))) && m->v_embed->fmt == F_BF16 && m->v_qkv_w[0]->fmt == F_BF16 &&
                m->v_fc1_w[0]->fmt == F_BF16 && m->p_l1->fmt == F_BF16 && m->p_l2->fmt == F_BF16;
  if (use_gpu) memset(x + (size_t)pre * C, 0, (size_t)npt * C * 4); else
#endif
  linear(m->v_embed, patches, npt, x + (size_t)pre * C);
  // CPE position embedding: resize to max(rows,cols)^2, crop, resize to (rows, cols) if needed
  int S = m->v_pos_side, md = rows > cols ? rows : cols;
  float *pos = f32_copy(m->v_pos), *p1 = malloc((size_t)md * md * C * 4);
  bilinear(pos, S, S, C, p1, md, md);
  float *p2 = malloc((size_t)rows * cols * C * 4);
  for (int r = 0; r < rows; r++) memcpy(p2 + (size_t)r * cols * C, p1 + (size_t)r * md * C, (size_t)cols * C * 4);
  for (size_t i = 0; i < (size_t)npt * C; i++) x[(size_t)pre * C + i] += p2[i];
  float *cls = f32_copy(m->v_cls); memcpy(x, cls, (size_t)pre * C * 4);
  free(pos); free(p1); free(p2); free(cls);
#ifdef HAVE_METAL
  if (use_gpu) { int r = vision_metal(m, patches, x, rows, cols, out); free(patches); free(x);
    if (getenv("NM5_VIS_SLEEP")) usleep((useconds_t)(atof(getenv("NM5_VIS_SLEEP")) * 1e6));   // diagnostic: idle gap before prefill
    return r; }
#endif
  free(patches);

  float *xn = malloc((size_t)T * C * 4), *qkv = malloc((size_t)T * 3 * C * 4), *att = malloc((size_t)T * C * 4);
  float *o = malloc((size_t)T * C * 4), *hb = malloc((size_t)T * MLP * 4);
  float sc = 1.f / sqrtf((float)hd);
  for (int L = 0; L < m->v_layers; L++) {
    float *n1w = f32_copy(m->v_n1w[L]), *n1b = f32_copy(m->v_n1b[L]), *n2w = f32_copy(m->v_n2w[L]), *n2b = f32_copy(m->v_n2b[L]);
    float *qb = f32_copy(m->v_qkv_b[L]), *pb = f32_copy(m->v_proj_b[L]), *b1 = f32_copy(m->v_fc1_b[L]), *b2 = f32_copy(m->v_fc2_b[L]);
    for (int t = 0; t < T; t++) layernorm(xn + (size_t)t * C, x + (size_t)t * C, n1w, n1b, C, m->v_eps);
    linear(m->v_qkv_w[L], xn, T, qkv); add_bias(qkv, qb, T, 3 * C);
    par_for((size_t)NHd * T, ^(size_t job) {
      int h = (int)(job % NHd), t = (int)(job / NHd);
      const float *q = qkv + (size_t)t * 3 * C + h * hd;
      float *s = malloc((size_t)T * 4), mx = -INFINITY, sum = 0;
      for (int j = 0; j < T; j++) {
        const float *k = qkv + (size_t)j * 3 * C + C + h * hd; float a = 0;
        for (int d = 0; d < hd; d++) a += q[d] * k[d];
        s[j] = a * sc; if (s[j] > mx) mx = s[j];
      }
      for (int j = 0; j < T; j++) { s[j] = expf(s[j] - mx); sum += s[j]; }
      float *ov = att + (size_t)t * C + h * hd; memset(ov, 0, hd * 4);
      for (int j = 0; j < T; j++) { const float *v = qkv + (size_t)j * 3 * C + 2 * C + h * hd; float p = s[j] / sum; for (int d = 0; d < hd; d++) ov[d] += p * v[d]; }
      free(s);
    });
    linear(m->v_proj_w[L], att, T, o); add_bias(o, pb, T, C);
    for (size_t i = 0; i < (size_t)T * C; i++) x[i] += o[i];     // layer_scale == 1 (not in checkpoint)
    for (int t = 0; t < T; t++) layernorm(xn + (size_t)t * C, x + (size_t)t * C, n2w, n2b, C, m->v_eps);
    linear(m->v_fc1_w[L], xn, T, hb); add_bias(hb, b1, T, MLP);
    for (size_t i = 0; i < (size_t)T * MLP; i++) hb[i] = 0.5f * hb[i] * (1.f + erff(hb[i] * 0.70710678f));
    linear(m->v_fc2_w[L], hb, T, o); add_bias(o, b2, T, C);
    for (size_t i = 0; i < (size_t)T * C; i++) x[i] += o[i];
    free(n1w); free(n1b); free(n2w); free(n2b); free(qb); free(pb); free(b1); free(b2);
  }
  // features (drop cls+registers) -> vision_final_layernorm -> pixel shuffle -> mlp1
  float *f = x + (size_t)pre * C;
  if (m->v_fln_w) {
    float *w = f32_copy(m->v_fln_w), *b = f32_copy(m->v_fln_b);
    for (int t = 0; t < npt; t++) layernorm(f + (size_t)t * C, f + (size_t)t * C, w, b, C, m->v_eps);
    free(w); free(b);
  }
  int orr = rows / 2, oc = cols / 2, C4 = 4 * C, nout = orr * oc;
  float *ps = malloc((size_t)nout * C4 * 4);
  for (int i = 0; i < orr; i++)
    for (int j = 0; j < oc; j++)
      for (int rr = 0; rr < 2; rr++)
        for (int cc = 0; cc < 2; cc++)
          memcpy(ps + ((size_t)i * oc + j) * C4 + rr * 2 * C + cc * C, f + ((size_t)(2 * i + rr) * cols + 2 * j + cc) * C, (size_t)C * 4);
  float *pn = f32_copy(m->p_norm);
  for (int t = 0; t < nout; t++) rmsnorm(ps + (size_t)t * C4, ps + (size_t)t * C4, pn, C4, 1e-5f);
  int PH = (int)m->p_l1->shape[0];
  float *ph = malloc((size_t)nout * PH * 4);
  linear(m->p_l1, ps, nout, ph);
  for (size_t i = 0; i < (size_t)nout * PH; i++) { float a = ph[i] > 0 ? ph[i] : 0; ph[i] = a * a; }
  linear(m->p_l2, ph, nout, out);
  free(x); free(xn); free(qkv); free(att); free(o); free(hb); free(ps); free(pn); free(ph);
  return nout;
}
