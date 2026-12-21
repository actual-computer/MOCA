// RADIO ViT-H/16 vision tower + pixel-shuffle + mlp1 projector (prefill-only, BF16 weights).
// Mirrors transformers' RadioModel and NemotronH_Omni VisionProjector (ps_version v2). See ARCH.md.
#include "engine.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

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

int vision_encode(model *m, const float *pix, int Hp, int Wp, float *out) {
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
            pp[(ch * P + py) * P + px] = (v - m->norm_mean[ch]) / m->norm_std[ch];
          }
    }
  linear(m->v_embed, patches, npt, x + (size_t)pre * C);
  // CPE position embedding: resize to max(rows,cols)^2, crop, resize to (rows, cols) if needed
  int S = m->v_pos_side, md = rows > cols ? rows : cols;
  float *pos = f32_copy(m->v_pos), *p1 = malloc((size_t)md * md * C * 4);
  bilinear(pos, S, S, C, p1, md, md);
  float *p2 = malloc((size_t)rows * cols * C * 4);
  for (int r = 0; r < rows; r++) memcpy(p2 + (size_t)r * cols * C, p1 + (size_t)r * md * C, (size_t)cols * C * 4);
  for (size_t i = 0; i < (size_t)npt * C; i++) x[(size_t)pre * C + i] += p2[i];
  float *cls = f32_copy(m->v_cls); memcpy(x, cls, (size_t)pre * C * 4);
  free(pos); free(p1); free(p2); free(cls); free(patches);

  float *xn = malloc((size_t)T * C * 4), *qkv = malloc((size_t)T * 3 * C * 4), *att = malloc((size_t)T * C * 4);
  float *o = malloc((size_t)T * C * 4), *hb = malloc((size_t)T * MLP * 4);
  float sc = 1.f / sqrtf((float)hd);
  for (int L = 0; L < m->v_layers; L++) {
    float *n1w = f32_copy(m->v_n1w[L]), *n1b = f32_copy(m->v_n1b[L]), *n2w = f32_copy(m->v_n2w[L]), *n2b = f32_copy(m->v_n2b[L]);
    float *qb = f32_copy(m->v_qkv_b[L]), *pb = f32_copy(m->v_proj_b[L]), *b1 = f32_copy(m->v_fc1_b[L]), *b2 = f32_copy(m->v_fc2_b[L]);
    for (int t = 0; t < T; t++) layernorm(xn + (size_t)t * C, x + (size_t)t * C, n1w, n1b, C, m->v_eps);
    linear(m->v_qkv_w[L], xn, T, qkv); add_bias(qkv, qb, T, 3 * C);
    dispatch_apply((size_t)NHd * T, DISPATCH_APPLY_AUTO, ^(size_t job) {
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
