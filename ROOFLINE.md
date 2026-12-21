# ROOFLINE (owner: A)

Decode is bandwidth bound: roofline tok/s = sustained read bandwidth / bytes read per token.

## Bytes per token (batch 1) — `uv run python ref/bytes_per_token.py 4096`
10.123 GB at ctx 4096 (weights 9.77 GB + SSM state r/w 0.336 GB + KV 0.017 GB). Breakdown:
mamba in/out FP8 4.383 | routed experts 22/512 x 40 layers 2.725 | shared experts NVFP4 0.991 |
MoE router+latent BF16 0.839 | lm_head FP8 0.537 | SSM state 0.336 | attn FP8 0.285 | misc 0.03.
Excludes vision tower (prefill only) and MTP head.

## Sustained bandwidth, M5 Max 128 GB (6 P? + 12 cores reported by hw.perflevel{0,1}.physicalcpu = 6, 12)
Commands: `bench/membw/membw <neon|sme> <threads> 8 5`, `bench/membw/gpubw` (8 GiB buffers, 1 GB = 1e9 B).
Measured 2026-12-20 while a ~12 MB/s download ran in the background.

| path | threads | best GB/s | median GB/s |
|---|---|---|---|
| CPU NEON | 6 | 220.1 | 217.9 |
| CPU NEON | 12 | 259.6 | 251.3 |
| CPU NEON | 18 | 265.4 | 258.5 |
| CPU SME2 | 6 | 216.1 | 202.1 |
| CPU SME2 | 12 | 260.7 | 256.9 |
| CPU SME2 | 18 | 265.8 | 257.0 |
| GPU Metal | - | 587.3 | 542.9 (mean) |

## Roofline decode tok/s (ctx 4096)
- CPU: 265.8 / 10.123 = **26.3 tok/s** (median-bw: 25.4)
- GPU: 587.3 / 10.123 = **58.0 tok/s** (mean-bw: 53.6)
CPU caps at ~45% of GPU bandwidth, so a CPU-only engine cannot beat a near-roofline Metal engine
on decode; the CPU target is >=80% of 26.3 tok/s. Levers that move the roofline itself: FP8->NVFP4
for mamba in/out (-2.2 GB/token, D/eval gated), MTP speculative decode (amortizes bytes over accepted
tokens).

## Engines vs roofline
| engine | decode tok/s | % CPU roofline | % GPU roofline | command |
|---|---|---|---|---|
| MLX q8 (NVFP4 native, FP8->MLX affine q8 g64) | 31.83 | 121.0 | 54.8 | `bench/run.sh mlx-q8 --n 128 --prompt-len 128` |
| MLX bf16 (NVFP4 native, FP8 values exact in bf16) | 8.38 | 31.9 | 14.4 | `bench/run.sh mlx-bf16 --n 128 --prompt-len 128` |

Both on the GPU (Metal), batch 1, 128-token random prompt, 128 greedy tokens, 2026-12-20, commit 396bc35
(bench/results.jsonl). Prefill: q8 305 tok/s, bf16 101 tok/s. Peak memory 75.2 / 81.2 GB.
**Baseline to beat: MLX q8, 31.8 tok/s.** It already exceeds the CPU roofline (26.3), so a CPU-only
engine cannot beat it on decode; beating it requires the GPU (Metal) path or fewer bytes/token
(MTP speculation, lower-bit mamba projections). The bf16 variant reads ~4.4 GB/token more (FP8 held as
bf16) and MLX's unquantized M=1 matmul path is slow; it is the accuracy reference, not a speed target.
