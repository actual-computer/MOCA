// Nemotron 3.5 Super VL engine (role C). See ARCH.md.
#pragma once
#include <stdint.h>
#include <stddef.h>

// ---------------- JSON (minimal, arena-backed) ----------------
typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;
typedef struct jval {
  jtype t;
  double num;
  const char *str;      // J_STR (NUL-terminated, unescaped) / object keys
  struct jval *kids;    // J_ARR / J_OBJ children
  const char **keys;    // J_OBJ keys
  int n;
} jval;
jval *json_parse(const char *text, size_t len);
void json_free(jval *v);
jval *json_get(const jval *o, const char *key);
double json_num(const jval *o, const char *key, double dflt);

// ---------------- tensors ----------------
typedef enum { F_NVFP4 = 1, F_FP8, F_BF16, F_F32, F_OTHER } tfmt;   // F_OTHER: unused (e.g. i64 buffers)
typedef struct {
  const char *name;
  tfmt fmt;
  int ndim;
  int64_t shape[4];
  const uint8_t *data;
  size_t nbytes;
  float scale;   // nvfp4 global_scale (weight_scale_2) or fp8 per-tensor weight_scale; 1 otherwise
} tensor;

// ---------------- kernel ABI (B swaps these for asm) ----------------
// y[m*ldy + n] = sum_k x[m*K + k] * W[n,k] * scale  for n in [n0,n1), m in [0,M)
// W layouts: nvfp4_t16x64 (weights/LAYOUT.md), fp8 e4m3 row-major [N,K], bf16 row-major [N,K].
// n0,n1 are multiples of 16 for nvfp4. Single-threaded; the engine splits N across threads.
typedef void (*gemm_fn)(const uint8_t *W, int N, int K, float scale,
                        const float *x, int M, float *y, int ldy, int n0, int n1);
typedef struct { gemm_fn nvfp4, fp8, bf16, f32; const char *name; } kernel_set;
extern kernel_set KS;
int kernels_asm_init_variant(const char *v);
void kernels_ref_init(void);
void kernels_neon_init(void);
int kernels_asm_init(void);   // returns 0 if asm kernels not linked

// ---------------- model ----------------
enum { L_MAMBA = 0, L_MOE, L_ATTN };
typedef struct {
  int type;
  tensor *norm; float *normw;
  // mamba
  tensor *in_proj, *out_proj, *conv_w, *conv_b, *A_log, *D, *dt_bias, *gnorm;
  float *A, *Dv, *dtb, *convw, *convb, *gnormw;  // fp32 copies of small params
  // attention
  tensor *q, *k, *v, *o;
  // moe
  tensor *gate, *gate_bias, *fc1, *fc2, *sh_up, *sh_down;
  tensor **ex_up, **ex_down;   // [n_experts]
  float *gatew;                // fp32 router weight [E, H]
  float *gateb;
  int attn_idx, mamba_idx;
} layer;

typedef struct {
  // llm config
  int H, n_layers, vocab, n_heads, n_kv, head_dim;
  int m_heads, m_head_dim, m_groups, d_state, d_conv, m_inner, conv_dim, in_proj_dim;
  int n_experts, top_k, n_group, topk_group, moe_inter, latent, sh_inter;
  float eps, routed_scale; int norm_topk;
  int n_attn, n_mamba;
  layer *L;
  tensor *embed, *norm_f, *lm_head;
  float *norm_fw;
  // mtp
  int has_mtp; layer mtp[2]; tensor *mtp_eh, *mtp_enorm, *mtp_hnorm, *mtp_fnorm;
  // vision
  int has_vision, v_layers, v_hidden, v_heads, v_patch, v_prefix, v_mlp, img_token;
  float v_eps; float norm_mean[3], norm_std[3]; float downsample;
  tensor *v_embed, *v_pos, *v_cls, *v_fln_w, *v_fln_b, *p_norm, *p_l1, *p_l2;
  tensor **v_qkv_w, **v_qkv_b, **v_proj_w, **v_proj_b, **v_fc1_w, **v_fc1_b, **v_fc2_w, **v_fc2_b,
         **v_n1w, **v_n1b, **v_n2w, **v_n2b;
  int v_pos_side;
  // storage
  const uint8_t *map; size_t map_bytes;
  int ntensors; tensor *T;
} model;

typedef struct {
  int max_ctx, pos;
  float *k, *v;          // [n_attn][n_kv][max_ctx][head_dim]
  float *ssm;            // [n_mamba][m_heads][m_head_dim][d_state]
  float *conv;           // [n_mamba][d_conv-1][conv_dim]
  // mtp attention kv
  float *mk, *mv; int mpos;
} state;

int model_load(model *m, const char *bin_path, const char *config_path);
tensor *model_find(model *m, const char *name);
state *state_new(const model *m, int max_ctx);
void state_free(state *s);
void state_reset(const model *m, state *s);
size_t state_bytes(const model *m, int max_ctx);

// ---------------- prefix cache ----------------
#define PCACHE_SLOTS 2
typedef struct {
  int has_img; uint64_t h0, h1; size_t sz; int ih, iw, intok;
} img_key;
typedef struct {
  int valid, len, has_mtp, has_img;
  int *ids;
  float *ssm, *conv, *last_hid;
  uint64_t img_h0, img_h1; size_t img_size;
} pckpt;
typedef struct {
  pckpt slot[PCACHE_SLOTS];
  img_key last_img;
} pcache;
void pcache_init(pcache *c);
void pcache_free(pcache *c);
void pcache_drop_after(pcache *c, int pos);
int pcache_match(const pcache *c, const model *m, const int *ids, int T, int need_mtp, const img_key *ik);
void metal_reset(model *m);
void metal_state_save(model *m, float *ssm, float *conv);
void metal_state_restore(model *m, const float *ssm, const float *conv);
int generate(model *m, state *s, const int *ids, float *x, int T, int n, float temp, float top_p, uint64_t seed,
             int spec, int eos, int *out, double *stats, void (*on_logits)(const float *, int, void *), void *ud);
int generate_cached(model *m, state *s, pcache *cache, const int *ids, float *x, int T,
                    int hit_slot, const int *save_slots, const int *save_lens, int nsave,
                    const img_key *ik, int n, float temp, float top_p, uint64_t seed,
                    int spec, int eos, int *out, double *stats,
                    void (*on_logits)(const float *, int, void *), void *ud);
// Run T tokens (embeddings x[T*H] already filled) from s->pos. Writes final hidden (pre norm_f) to hid
// [T*H] if non-null and logits for the last `nlogits` rows into logits[nlogits*vocab].
void forward(model *m, state *s, float *x, int T, float *hid_out, float *logits, int nlogits);
void embed_tokens(model *m, const int *ids, int T, float *x);
void lm_head(model *m, const float *hid, int T, float *logits);  // applies norm_f
// MTP: given last hidden (pre norm_f) and the token sampled after it, produce draft logits.
void mtp_step(model *m, state *s, const float *hid, int tok, float *hid_out, float *logits);
// vision: pixels [3,Hp,Wp] float in [0,1] -> out[(Hp/32)*(Wp/32) * H]
int vision_encode(model *m, const float *pix, int Hp, int Wp, float *out);
int vision_encode_ex(model *m, const float *pix, int Hp, int Wp, int prenorm, float *out);

// ---------------- ops ----------------
gemm_fn kernel_for(const tensor *W);
extern double g_prof[4]; extern int g_prof_on;
void linear(const tensor *W, const float *x, int M, float *y);          // multithreaded over N
void linear_st(const tensor *W, const float *x, int M, float *y);       // single-threaded
void rmsnorm(float *y, const float *x, const float *w, int n, float eps);
float bf16f(uint16_t v);
void to_f32(const tensor *t, float *out);    // bf16/f32 small tensors
float *f32_copy(const tensor *t);
double now_s(void);
// Parallel loop on B's spinning thread pool (kernels/nm5_mt.c); nested calls run serially.
void par_for(size_t n, void (^fn)(size_t i));
extern int g_threads;
