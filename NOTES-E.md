# NOTES-E (engine owner after C; phase 2, real weights)

## Conversion (D's converter, real checkpoint)
`uv run --python 3.13 --with numpy weights/convert.py convert models/nemotron-nvfp4 models/packed/model.bin`
-> 43079/43079 tensors, 74.993 GB, ~12 min. `convert.py verify models/nemotron-nvfp4 models/packed/model.bin`
-> "verify OK: 220 tensors bit-exact (193 nvfp4 dequant-equal)". `models/packed/` is gitignored
(models/.gitignore); copy config.json next to model.bin. One i64 tensor (vision_model.summary_idxs) is
now skipped by the engine instead of aborting the load.

## Accuracy gate on real weights (`engine/test/eval_real.sh <name> [m5 args]`, then eval/run.py check)
All 8 golden prompts, 555 positions (prompt + 32 golden greedy tokens), all-position logits.
| variant | top-1 | KL mean | v1.1 gate (>=98%, <=0.005) |
|---|---|---|---|
| neon (exact fp32 activations) | 98.57% | 0.00061 | pass |
| asm-fp8 (B fp8 asm, fp16 act) | 98.57% | 0.00067 | pass |
| asm-nvfp4 (B int8-act nvfp4 only) | 98.02% | 0.00455 | pass (marginal) |
| asm-fp (fp8 + bf16-act bf16 asm) | 97.94% | 0.00869 | FAIL |
| asm (nvfp4 int8 + fp8 + bf16 asm) | 98.41% | 0.00102 | pass |
| asm-nf8 (nvfp4 int8 + fp8 asm, bf16 exact) | 98.24% | 0.00675 | FAIL |
| metal (role G kernels, half activations) | 98.83% | 0.00224 | pass |
Errors are not smooth: they come from a few positions (p04 pos 51, p06 pos 25) where reduced-precision
activations flip a near-tie (KL up to 3 at one position, logit diff up to 20). Deterministic (3 identical
reruns). Whether a variant hits one of these is partly luck, so `asm` passing while `asm-fp` fails is not
a contradiction. Verdict on B's int8-activation NVFP4 kernel: NOT a reliable pass. Alone it scrapes by (KL 0.00455),
with fp8 asm it fails (0.00675), in `asm` it passes (0.00102) only because no near-tie flipped. Exact
CPU kernels (neon / asm-fp8) and Metal pass with margin. B: an fp16/fp32-activation nvfp4 GEMV (fmlal)
at >150 GB/s is still the fix.
NOTE for A: eval/run.py `pass` still uses v1 thresholds (0.99 / 0.01); CONTRACT §6 v1.1 says 0.98 / 0.005.
The table applies v1.1 by hand. Exact fp32 engine vs golden = 98.57% / 0.0006, i.e. the golden's own noise.

## CONTRACT fix proposal (A): §Vision projector `mlp1.0` is RMSNorm (weight only, eps 1e-5), not LayerNorm.
Source: models/nemotron-nvfp4/modeling_nemotron_h_omni.py `NemotronH_Omni_Reasoning_V3MLP`
("Projector MLP: RMSNorm -> linear1 -> ReLU² -> linear2"), self.norm = NemotronH_Omni_RMSNorm; no mlp1.0.bias
in the index. The LayerNorm is `vision_final_layernorm` (before pixel shuffle). Engine already matches.

## MTP (verified on real weights)
Concat order emb first is right, but the hidden fed to hnorm must be norm_f(h) (post final norm), not the
raw last-layer output. p00, 64 tokens, `--spec --kernels asm-nf8`:
| variant | drafts accepted / verify calls |
|---|---|
| emb-first, norm_f(h) (new default) | 20/21 |
| emb-first, raw h (C's original) | 10/31 |
| h-first (raw or norm_f) | 0/41 |
128-token runs (p01,p03,p05,p07): 61/66, 60/67, 63/64, 63/64 accepted = 247/261 = 94.6%; spec output
identical to greedy (p07 checked). Env knobs NM5_MTP_ORDER=he, NM5_MTP_HID=raw for the old variants.
CPU tok/s does not improve (p07 7.61 -> 7.72) because B's GEMVs re-read weights per row (T=2 verify costs
~2x) and NEON M-blocked kernels are slower still (NM5_ASM_M1ONLY=1: 4.0 tok/s). Gain needs M=2 kernels
(one weight pass for two rows) on CPU (B) or GPU (G). With 94.6% acceptance, a T=2 verify that costs ~1.1x
a T=1 step would give ~1.75x tokens per step.

## Requests
- G: M=2 (and M<=4) variants of nvfp4/fp8/bf16 GEMV + MoE + SSM/conv state checkpoint -> MTP on Metal.
- B: M=2 fp8/nvfp4 GEMV (shared weight pass) for CPU spec decode.
- Everyone: the machine is shared. Two 70+ GB weight sets (MLX checkpoint + packed) do not both fit in
  page cache; concurrent MLX runs evict models/packed and CPU decode drops to 1.5-3 tok/s (first touch
  from disk). CPU numbers below are best-of on a quiet machine.

## Speed, real weights (bench/run.sh m5 --n 128 --prompt-len 128 --model models/packed --eos -1 [...])
| engine variant | decode tok/s | prefill tok/s | % roofline | gate v1.1 | vs MLX q8 31.8 |
|---|---|---|---|---|---|
| m5 metal (NM5_BACKEND=metal, G's kernels, 1 cmd buffer/token) | 46.1 | 37.7 | 79.3% GPU (58.1) | pass 98.83% / 0.0022 | 1.45x |
| m5 cpu asm (16 thr) | 8.16 | 11.2 | 31.0% CPU (26.3) | pass 98.41% / 0.0010 (fragile) | 0.26x |
| m5 cpu asm-nf8 (16 thr) | 7.5 * | 10.1 | 28.6% CPU | FAIL KL 0.0067 | 0.24x |
| m5 cpu asm-fp8 (16 thr) | 3.57 | 6.7 | 13.6% CPU | pass 98.57% / 0.0007 | 0.11x |
| m5 cpu neon exact (16 thr) | 2.71 * | 4.5 | 10.3% CPU | pass 98.57% / 0.0006 | 0.09x |
| m5 cpu asm-nf8 + MTP spec (p07, 128 tok) | 7.72 | - | - | lossless (= greedy) | 0.24x |
\* direct `engine/m5 --prompt-len 128 --n 64 --threads 16 --bench --kernels K`, not via run.sh.
Metal prefill is token by token (no GEMM yet). Hybrid CPU+GPU scheduling not adopted: the GPU step is one
command buffer with no CPU sync; CPU and GPU share the same DRAM, so CPU work cannot add bandwidth.
CPU gap to roofline: isolated kernels on real tensors reach 200-250 GB/s (`engine/build/kbench_model
models/packed asm 16`, hot) but in the full decode the per-layer times imply ~75-90 GB/s; cause not
isolated (suspects: page-table walks over a 75 GB map with 16 KiB pages, ~10 par_for per layer).
