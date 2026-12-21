# CONTRACT v1 (owner: A). Propose changes in NOTES-<role>.md; A merges here.

Source of truth: models/nemotron-nvfp4/config.json (llm_config), hf_quant_config.json, the
safetensors headers (ref/tensors.json, ref/tensor_summary.txt) and engine/ref_src/modeling_nemotron_h.py.
Every shape below was read from those files, not assumed.

## 1. Language model (decode path)
- hidden H=4096, vocab 131072, 88 layers, eps 1e-5 (RMSNorm, weight only), no tied embeddings.
- Pattern `layers_block_type`: 40 mamba, 40 moe, 8 attention (layers 7,16,25,36,47,58,69,78 per
  config list order; derive from config, never hardcode). Block: `x += mixer(rmsnorm(x)*norm.w)`.
- Final: `norm_f` RMSNorm -> lm_head [131072,4096] FP8.
- Prefix of every LM tensor: `language_model.backbone.layers.{L}.` (`mixer.*`, `norm.weight`).

### Mamba-2 mixer (40 layers)
| tensor | dtype | shape |
|---|---|---|
| in_proj.weight | FP8 e4m3, per-tensor f32 `weight_scale` (scalar), `input_scale` [1] | [18560, 4096] |
| out_proj.weight | FP8 e4m3, per-tensor scale | [4096, 8192] |
| conv1d.weight / .bias | BF16 | [10240,1,4] / [10240] |
| A_log, D, dt_bias | BF16 | [128] |
| norm.weight (gated grouped RMSNorm) | BF16 | [8192] |
- in_proj split (order): z[8192] | xBC[10240] = x[8192],B[8*128],C[8*128] | dt[128].
- heads 128 x head_dim 64, n_groups 8 (16 heads share one B/C group), d_state 128, conv k=4 causal,
  SiLU after conv. dt = softplus(dt + dt_bias) (time_step_limit = [0, inf], no clamp). A = -exp(A_log).
- Decode step per head h: dA=exp(dt*A); S[h] = S[h]*dA + dt*x[h] (outer) B[g]; y = S[h]·C[g] + D*x.
- y = grouped RMSNorm(y * silu(z)) with group 1024 (8192/n_groups), norm_before_gate=False, then out_proj.
- State: SSM fp32 [128,64,128] per layer (4 MiB), conv state [10240,3].

### Attention (8 layers): GQA 32 q heads, 2 kv heads, head_dim 128, NO RoPE (NoPE), scale 1/sqrt(128),
no bias. q_proj [4096,4096], k_proj/v_proj [256,4096], o_proj [4096,4096], all FP8 per-tensor.
KV cache: FP8 e4m3 is the checkpoint's scheme (kv_cache_quant_algo FP8); engine may keep bf16 first.

### Latent MoE (40 layers)
- router `gate.weight` BF16 [512,4096] (compute in fp32), `gate.e_score_correction_bias` F32 [512].
  s = sigmoid(W x); choose top-22 of (s + bias) (n_group=1); weights = s[top] / sum(s[top]) * 5.0.
- `fc1_latent_proj` BF16 [1024,4096]: l = fc1(x)  (routed experts run in the 1024-d latent space).
- expert e (512): up [2688 <- 1024], down [1024 <- 2688], act relu2 = relu(x)^2. No gate proj.
  routed = sum_e w_e * down_e(relu2(up_e(l))); out = fc2_latent_proj BF16 [4096,1024] (routed).
- shared expert (always on, operates on x, not latent): up [5376 <- 4096], down [4096 <- 5376], relu2.
- y = fc2(routed) + shared(x).

### NVFP4 tensors (all routed + shared expert up/down)
- `.weight` U8 [N, K/2]: two e2m1 per byte, low nibble = even k. `.weight_scale` F8_E4M3 [N, K/16]
  (one scale per 16 consecutive k). `.weight_scale_2` F32 scalar (global). `.input_scale` F32 (static
  activation scale; only for a W4A4 path; W4A16 ignores it).
- W[n,k] = e2m1(q) * e4m3(scale[n,k/16]) * weight_scale_2.
- Shapes: expert up U8[2688,512]/scale[2688,64]; expert down U8[1024,1344]/scale[1024,168];
  shared up U8[5376,2048]/[5376,256]; shared down U8[4096,1344*2]/[4096,336].
- Note: down K=2688 is 42 groups of 64, so 16x64 tiles fit exactly; N=1024/2688/4096/5376 all %16==0.
- Folding trick (exact): relu2(g*u)=g^2 relu2(u) so per-expert globals may be folded into the routing
  weight: c_e = g_down * g_up^2.

### FP8 tensors: W = e4m3(q) * weight_scale (per-tensor scalar). Mamba in/out, attention qkvo, lm_head.

### MTP (num_nextn_predict_layers=1, `language_model.mtp.layers.{0,1}`): one attention block + one MoE
block, BF16 attention weights, NVFP4 experts; `eh_proj` [4096, 8192] on concat(enorm(emb), hnorm(h)),
`final_layernorm`. Optional speculative path (phase 2). Shares embedding/lm_head.

### Vision (prefill only, phase 2): RADIO ViT-H/16 (32 blocks, 1280, BF16) + mlp1 projector
(LayerNorm 5120 -> 20480 -> 4096), pixel-shuffle downsample 0.5, image token id 18.

## 2. Bytes per decoded token (batch 1, ctx 4096) — `uv run python ref/bytes_per_token.py 4096`
10.123 GB total: mamba FP8 4.383, routed experts 2.725, shared 0.991, gate+latent BF16 0.839,
lm_head 0.537, SSM state r+w 0.336, attn 0.285, rest <0.03. See ROOFLINE.md.

## 3. Packed layout: adopt D's weights/LAYOUT.md (nvfp4_t16x64: 16 rows x 64 k = 512 B nibbles + 64 B
e4m3 scales, K-fastest per row-tile, per-tensor f32 global in manifest, 16 KiB page-aligned experts)
with these amendments: (a) for each expert store up then down contiguously, one span; (b) manifest
records `global_scale` (weight_scale_2) and `input_scale`; (c) FP8 tensors row-major raw + f32 scale;
(d) BF16 gate/latent kept BF16 (D may propose FP8/NVFP4 later, gated by eval/); (e) converter must be
streaming (one safetensors tensor at a time, peak RSS < 8 GB).

## 4. Kernel C ABI = engine/engine.h `gemm_fn` (C proposal, accepted):
`void f(const uint8_t *W, int N, int K, float scale, const float *x, int M, float *y, int ldy, int n0, int n1)`
y[m*ldy+n] = sum_k x[m*K+k]*W[n,k]*scale over n in [n0,n1); n0,n1 %16==0 for nvfp4. Activations fp32.
Single-threaded; engine partitions N. Kernels must not allocate.

## 5. Bench CLI (bench/, A): `bench/run.sh <engine> [--tokens N] [--prompt-file f]` prints one JSON line
{engine, prompt_tokens, gen_tokens, prefill_tok_s, decode_tok_s, bytes_per_token, roofline_cpu_tok_s,
roofline_gpu_tok_s, pct_roofline}. Engines: `mlx` (baseline), `m5` (our engine: `engine/m5 --bench`).
Our engine must accept `--model <dir> --prompt-ids <file> --n <N> --dump-logits <file.f32>`.

## 6. Accuracy (eval/, A) — v1.1
- Golden: eval/golden/p00..p07.npz = MLX with exact weights (NVFP4 native, FP8 e4m3 values exact in bf16,
  scale applied to output) and fp32 activations, 8 chat prompts + 32 greedy tokens each (434 positions).
  `ref/.venv/bin/python eval/run.py golden`. Independently checked against ref/np_ref.py (pure numpy fp32,
  formulas of §1): p07 first 12 positions KL mean 0.00064, max 0.0060, top-1 11/12 (one near-tie).
- Candidate engines write float32 logits [T,V] for the golden ids to <dir>/<name>.f32
  (`--dump-logits`), then `eval/run.py check --cand <dir>`.
- Gate: mean KL(golden||cand) <= 0.005 nats AND top-1 agreement >= 98%. (v1 asked 99% top-1; the
  exact-weight MLX run with bf16 activations scores 98.7%, so 99% would reject activation rounding alone.)
  Measured: mlx-q8 top1 99.07% KL 0.0019 (pass); mlx-bf16-act top1 98.71% KL 0.0044 (pass).
- Lower-bit/pruning experiments (D) report the same numbers; no accuracy claim without eval/run output.
