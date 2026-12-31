# engine/ ARCH (role C)

Small portable C (C11 + clang blocks for parallel loops) around B's assembly kernels. ~1.4 kLOC.

## Files
| file | role |
|---|---|
| engine.h | types, kernel ABI (`gemm_fn`, CONTRACT section 4), model/state structs |
| json.c | minimal arena JSON (config.json, the ~170k-entry manifest) |
| model.c | mmap of D's `model.bin` (zero-copy, MAP_SHARED, read-only) + manifest; Nemotron-H forward: Mamba-2, GQA attention, latent MoE, MTP head |
| vision.c | RADIO ViT-H/16 + CPE position interpolation + final LayerNorm + pixel-shuffle (v2) + mlp1 projector |
| gen.c | prefill/decode loop, sampling (greedy, temperature, top-p), MTP self-speculative decoding |
| ops.c | reference + NEON kernels (nvfp4_t16x64, fp8 e4m3, bf16, f32), threaded `linear`, spinning thread pool `par_for` |
| kernels_asm.c | adapters from B's asm (kernels/include/nm5_kernels.h) to the engine ABI |
| main.c | `m5` CLI |
| test/tiny_golden.py | tiny synthetic checkpoint in the shipped formats + golden logits/greedy/vision from HF transformers 5.27 modeling code |
| test/test_tiny.c | engine vs golden, per kernel set |
| test/make_synth.py | full-shape synthetic checkpoint (subset of layers) for speed measurement |
| test/kbench*.c | per-kernel / per-tensor GB/s |

## Model (all dims read from config.json; nothing hardcoded)
- Block: `x += mixer(rmsnorm(x) * norm.w)`; `layers_block_type` selects mamba / moe / attention.
- Mamba-2: in_proj (FP8) -> z | xBC | dt; causal depthwise conv k=4 + SiLU (conv state [3, conv_dim]);
  dt = softplus(dt + dt_bias), dA = exp(dt * -exp(A_log)); per head h (16 heads per B/C group):
  S = S*dA + dt*x (outer) B; y = S.C + D*x; y = grouped RMSNorm(y * silu(z)) (group = inner/n_groups,
  gate before norm); out_proj (FP8). SSM state fp32 [heads, head_dim, d_state].
- Attention: GQA, no RoPE, scale 1/sqrt(head_dim), fp32 KV cache [layer][kv_head][ctx][head_dim].
- Latent MoE: router = bf16 GEMV (fp32 accumulate) -> sigmoid; top-k of (score + e_score_correction_bias);
  weights = score / sum * routed_scaling_factor. Routed experts run in the latent space
  (fc1_latent_proj -> experts (relu2) -> fc2_latent_proj); shared expert runs on x. y = fc2(routed) + shared(x).
- Grouped expert execution: tokens are bucketed by expert (counting sort), then two parallel phases,
  each split into (expert x 16-row-aligned chunk) jobs so 22 active experts keep all cores busy:
  phase 1 up+relu2, phase 2 down; weighted scatter-add per (token, k).
- MTP (num_nextn_predict_layers=1; `mtp.layers.0` = eh_proj/enorm/hnorm + attention, `mtp.layers.1` =
  MoE + final_layernorm): x = eh_proj(concat(enorm(emb(tok_{t+1})), hnorm(h_t))) -> attn block -> MoE block
  -> final_layernorm -> shared lm_head. Own KV cache. HF does not implement MTP (`mtp.*` ignored on
  load), so this follows the Megatron/DeepSeek-V3 definition; the concat order (emb first) is the
  DeepSeek-V3 convention and is unverified until real weights land (draft acceptance rate will tell).
- Vision: pixels [3,H,W] in [0,1] (H,W multiples of 32) -> (x-mean)/std -> 16x16 patches (c,py,px order)
  -> embedder -> + bilinear(align_corners=False) resized CPE pos_embed (to max(h,w)^2, crop) -> prepend
  10 cls/register tokens -> 32 pre-LN blocks (qkv bias, GELU(erf) MLP; layer-scale is 1, absent from the
  checkpoint) -> drop prefix -> vision_final_layernorm -> pixel shuffle 0.5 (token (i,j) channel
  = rr*2C + cc*C + c from (2i+rr, 2j+cc)) -> RMSNorm(1e-5) -> linear1 -> relu2 -> linear2. Rows replace
  `<image>` (id 18) tokens in order. 512x512 -> 256 rows. (CONTRACT says LayerNorm for mlp1.0; the
  reference code is RMSNorm, which is what is implemented and what the golden test checks.)

## Weights / formats (zero copy)
`model.bin` is mmapped once; tensors point into the map. nvfp4_t16x64 tiles (D LAYOUT v2), FP8 e4m3
row-major with per-tensor `global_scale`, BF16/F32 raw. Only small vectors (norm weights, A, D, dt_bias,
conv, biases) are copied to fp32 at load.

## Decode / prefill / speculative
- `forward(x[T,H])` handles any T (prefill, chunked prefill and decode share one path; caches advance by T).
- Spec decode (`--spec`): draft d = argmax MTP(h_last, y); verify [y, d] in one T=2 forward with a
  Mamba state checkpoint after row 0 (conv + SSM). Accept iff the target token sampled from row 0 == d
  (exact for any temperature since the target is always sampled from the main model); on reject, restore
  the checkpoint and pos -= 1 (KV row is overwritten later). MTP sees only confirmed (h_t, tok_{t+1}) pairs.

## Threading
`par_for` = spinning pthread pool (workers yield-spin ~100k iterations, then condvar). Replacing GCD
`dispatch_apply` with it took the 4-layer full-shape decode from 28.7 to 97.5 tok/s (same kernels;
commands below) because decode issues ~10 parallel loops per layer.

## Accuracy (make test; HF transformers 5.27 NemotronHForCausalLM / RadioModel in fp32 on dequantized weights)
`./build/test_tiny test/tiny` (6-layer tiny model: mamba/moe/attn, 8 experts top-3, latent MoE, FP8 + NVFP4 + BF16):
| kernels | prefill logits rel L2 | token-by-token | chunked | greedy 16 | spec (MTP) | spec (oracle drafts, 7/8 accepted) | vision rel L2 |
|---|---|---|---|---|---|---|---|
| ref | 1.19e-6, top1 24/24 | same | same | exact | exact | exact | 7.1e-7 |
| neon | 9.4e-7, top1 24/24 | same | same | exact | exact | exact | 9.7e-7 |
| asm (B's int8-activation nvfp4 GEMV) | 1.7e-2, top1 23/24 | same | same | diverges at token 1 | diverges | diverges | 9.7e-7 |
The asm nvfp4 path quantises activations to int8 per 64 (B's test: ~0.7% rel error per matmul); on the
tiny random model that flips greedy tokens. Whether it passes the CONTRACT gate (>=99% top-1, KL<=0.01)
on the real model must be decided by A's eval on real weights; default kernels are `neon` until then.

## Kernel swap status
| op | default | asm available | status |
|---|---|---|---|
| nvfp4 GEMV (experts, shared) | neon (exact fp32) | `nm5_gemv_nvfp4_t16` | swapped in under `--kernels asm`; accuracy gate pending real-model eval |
| fp8 GEMV (mamba, attn, lm_head) | neon (e4m3->fp16 bit move, 4 rows/x load) | `nm5_gemv_fp8` | adapter written (HAVE_ASM_FP8), B's gemv_fp8.S did not assemble at time of writing |
| bf16 GEMV (router, latent, vision) | neon | - | |
| prefill GEMM | row kernels with M-blocking | `nm5_mt_gemm_nvfp4`, `nm5_mt_gemm_f32(bf=1)` | not yet wired (prefill/vision compute bound; next step) |
| SSM step, attention, norms | C | `nm5_ssm_step_f32`, `nm5_attn_decode_f16`, ... | not yet wired (small share of bytes) |

## Speed (synthetic full-shape checkpoint; real weights not downloaded yet: 626 MB of 75 GB at writing)
`uv run --python 3.13 --with numpy engine/test/make_synth.py engine/test/full` (layers mamba, moe, attention, moe
at real shapes, 512 experts, vocab 131072; 5.0 GB), then
`./m5 --model test/full --ids "1 500 ... 1900" --n 48 --bench --kernels {neon|asm}` (16-token prompt).
Per-layer decode times x (40 mamba, 40 moe, 8 attn, 1 lm_head) extrapolate to the 88-layer model.
The machine was shared with other agents' benchmarks; repeated runs varied up to 4x. Best of 3:
| kernels | mamba layer | moe layer | attn layer | lm_head | extrapolated 88-layer | % CPU roofline (26.3) |
|---|---|---|---|---|---|---|
| neon | 1.095 ms | 2.023 ms | 0.413 ms | 4.058 ms | 132.1 ms = 7.6 tok/s | 29% |
| asm | 1.047 ms | 0.843 ms | 0.378 ms | 3.925 ms | 82.5 ms = 12.1 tok/s | 46% |
Kernel-only bandwidth (`build/kbench 131072 4096 18 [asm]`, 18 threads): fp8 neon 147.7 GB/s, nvfp4 neon
70.6 GB/s, nvfp4 asm 227.0 GB/s, bf16 232 GB/s. Mamba layers are ~110 MB FP8 each, so at 1.05 ms they
run at ~105 GB/s: fp8 GEMV + non-GEMV work (scan/conv/norm ~0.2 ms) are the next targets, then MTP.
Not measured yet: real-model tok/s, MTP acceptance, vision encoder latency at 512x512 (NEON bf16 row
kernels; expected compute bound -> needs B's SME bf16 GEMM).

## CLI (CONTRACT section 5)
`m5 --model <dir|model.bin> (--prompt-ids f | --ids "1 2 3") [--n N] [--temp T --top-p P --seed S] [--spec]
[--image f.ppm|f.f32 --image-hw HxW] [--dump-logits f.f32] [--dump-prompt-logits f.f32]
[--kernels ref|neon|asm] [--threads N] [--ctx N] [--bench] [--eos ID]`. Prints generated ids; `--bench`
adds a JSON line (prefill/decode tok/s, load s, vision s, forward calls, accepted drafts, ms per layer type).
`--dump-logits` writes one fp32 [vocab] row per generated token; `--dump-prompt-logits` writes all prompt
positions and exits (for eval/ golden comparison). Tokenization is outside the engine (ids in/out).

## Build
`make` (engine + test), `make test` (generates test/tiny via uv + torch + transformers if missing).
B's .S/.c files are compiled into `build/k/` from kernels/ sources (read-only use).

## Phase 2 (role E, real weights) — see NOTES-E.md for the tables and commands
- `metal_fwd.c`: NM5_BACKEND=metal (build `make METAL=1`, links metal/build/libnm5metal.a): full decode
  step on the GPU through G's shim, weights zero-copy from the mmap, own GPU state (SSM, conv, fp16 KV).
  Phase 3: T-row forward (multi-row GEMVs), batched prefill, pipelined greedy decode, MTP `--spec` on the GPU with
  double-buffered Mamba state (greedy only). 49.96 tok/s greedy, ~69.6 tok/s effective with MTP, 130 tok/s prefill;
  see NOTES-G.md phase 3. forward() calls metal_forward(); generate() calls metal_decode() when temp <= 0.
- Kernel variants `--kernels neon|asm|asm-fp|asm-fp8|asm-nvfp4|asm-nf8` (kernels_asm.c); B's fp8/bf16 asm
  now linked (B fixed the gemv_fp8.S assemble error upstream). NM5_ASM_M1ONLY=1 sends M>1 to NEON.
- MTP input is norm_f(h) (was raw h): acceptance 94.6% on real weights; NM5_MTP_ORDER / NM5_MTP_HID knobs.
- `--prompt-len N` (deterministic random prompt for bench/run.sh), `NM5_PREFAULT=1` (pre-map every page),
  `test/eval_real.sh` (accuracy gate on real weights), i64 tensors skipped.

## Resident serve mode & prefix cache (`--serve`)
- `m5 --model <dir> --serve [--ctx N] [--no-cache]` keeps weights, Metal buffers and tokenizer loaded across
  requests, reading one JSON object per stdin line (`prompt`, `system`, `think`, `image`, `n`, `temp`, `top_p`,
  `seed`, `spec`) and exiting 0 on EOF. Internal KV is sized `ctx + 8` (default `ctx = 32768`) for speculative
  lookahead; with `NM5_BACKEND=metal`, `state_new()` skips allocating the unused CPU KV arrays (`k, v, mk, mv`).
- Stdout frames are length-prefixed (`<kind> <bytes>\n<payload>`, flushed per frame):
  - `T`: raw UTF-8 answer bytes streamed as tokens are generated.
  - `D`: per-request bench JSON (includes `cached_tokens`).
  - `E`: non-fatal request error (engine stays alive; server returns HTTP 500).
  - `O`: machine-readable context overflow `{"need":N,"ctx":C,"message":"..."}`; when `--ctx` was not fixed,
    `nemotron-metal serve` restarts the engine once at the next doubling of the default `>= N` (capped at
    `config.json`'s `max_position_embeddings` if present), stays at that size, and retries once; with explicit
    `--ctx` (or unrecoverable overflow), the server keeps the engine alive and returns HTTP 400.
- Prefix cache (2 checkpoint slots, disabled by `--no-cache` which resets state every request):
  - Slot 0 is saved just before the image/user text, slot 1 just after the user text (byte offsets from `tok_chat()`).
    `flatten()` in `nemotron-metal` renders earlier turns as real chat turns: those before the image's turn at the end
    of the system text, the rest after it in the user text. So the next request starts with slot 1's tokens, and one
    with a new image starts with slot 0's. Reuse always compares token IDs; `find_prefix_len()` only steps slot 0 back
    when its last newline would merge with the text that follows.
  - Each slot stores token IDs, Mamba SSM+conv snapshots, the crossing hidden row `h_{L-1}` (so MTP continues
    from `mpos = L - 1` with `(h_{L-1}, ids[L])`), `has_mtp` (so `spec=1` never reuses a `spec=0` slot), and
    a 128-bit image hash+size (skipping `tok_image` and `vision_encode` when an unchanged image sits inside the
    cached prefix). Any slot with `len > cached` is invalidated before KV/Mamba state is mutated.
