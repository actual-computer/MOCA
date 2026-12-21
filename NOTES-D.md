# NOTES-D (weights/)

Status
- weights/convert.py v2: streaming + resumable; layout planned from real shard headers
  (weights/fetch_headers.py range-fetches all 88 headers). Manifest v2 in weights/LAYOUT.md;
  compatible with engine/model.c (names unchanged, fp8 `global_scale` emitted).
- Real-tensor round trip: `uv run --python 3.13 --with numpy weights/verify_remote.py 6` -> 6 random
  routed experts (layers 5..85) pack->unpack dequant-equal to direct HF dequant; scale group 16
  confirmed ([N, K/16] e4m3), no NaN scale codes. `convert.py verify` does the same on local shards.
- Full conversion waits on the download (link measured 55 Mbit/s, 756 ms RTT by `networkQuality`).
  Run: `uv run --python 3.13 --with numpy weights/convert.py convert models/nemotron-nvfp4 <out>/model.bin`
  repeatedly as shards land (idempotent).

Proposal for CONTRACT.md (A): manifest v2 as in LAYOUT.md; requant variants are separate .bin files
with the same names, `fmt` decides the kernel (B already has nvfp4 + fp8 GEMV).

Bytes/token levers (`uv run --python 3.13 weights/variants.py`, weights only):
  9.766 GB baseline | 7.848 mamba in/out FP8->NVFP4 (-19.6%) | 7.512 +latent BF16->FP8 (-23.1%)
  | 7.277 +lm_head NVFP4 (-25.5%) | 7.153 +attn NVFP4 (-26.8%) | top-k 16: 9.022 (-7.6%)
Weight-space error on real tensors (`weights/requant_error.py`; proxy, NOT accuracy):
  mamba L4 in_proj/out_proj FP8->NVFP4: rel RMS 0.093, cos(Wx) 0.9957
  latent fc1/fc2 + router gate BF16->FP8: rel RMS 0.027, cos 0.9996; latent BF16->NVFP4: 0.094
Accuracy deltas: pending A's eval + a running engine (nothing measured yet; no numbers claimed).
MTP: 1 MTP layer present; C's engine has MTP spec decode; acceptance rate needs the full model.

## Phase 2: measured accuracy of bytes/token variants (real model, eval gate CONTRACT §6)
Method: `ref/.venv/bin/python weights/eval_variants.py <variant...>` = A's MLX reference, exact weights,
fp32 activations (same as golden), requantised with the converter's own numerics; 8 prompts, 535 positions;
gate KL <= 0.005 AND top-1 >= 98%. Raw lines: weights/results/variants.jsonl. GB/token = weights only
(add 0.35 GB SSM/KV state). Baseline 9.766.

| variant | GB/token | KL | top-1 | gate |
|---|---|---|---|---|
| base (reproduces golden) | 9.766 | 0.0 | 100% | pass |
| mamba in_proj FP8->NVFP4 | 8.436 | 0.0089 | 97.56% | FAIL |
| mamba out_proj FP8->NVFP4 | 9.179 | 0.0116 | 96.07% | FAIL |
| mamba in+out NVFP4 | 7.848 | 0.0174 | 94.13% | FAIL |
| latent fc1/fc2 BF16->FP8 (per-tensor) | 9.430 | 0.00495 | 98.20% | pass (marginal) |
| lm_head FP8->NVFP4 | 9.531 | 0.0232 | 91.54% | FAIL |
| attn qkvo FP8->NVFP4 | 9.642 | 0.0063 | 98.62% | FAIL |
| top-k 22->16 | 9.022 | 0.0200 | 94.32% | FAIL |
| stacked: all mamba + all latent | 7.512 | not run (each part already fails) | | FAIL |
Calibrated fitting (local, minutes): MSE-optimal per-group e4m3 scale + global search (`:fit`):
mamba_in KL 0.0104 / 98.11% (no gain). AWQ (per-input-channel scale, alpha grid, calibration prompts
disjoint from eval; foldable exactly into the preceding RMSNorm weights): mamba_in 0.0060/94.3%, mamba_out
0.0095/98.2%, mamba in+out 0.0103/95.8% (KL -41% vs plain, still FAIL). latent per-row FP8: 0.0048/98.75%.

Sensitivity is strongly depth-dependent and non-additive (`weights/results/sweep.jsonl`: 160 single-tensor
swaps). Early layers (0-41) and mamba_in L75 (alone: KL 0.069) are fragile; layers >=43 are ~free.
Greedy/threshold stacks (`eval_variants.py stack weights/results/sweep.jsonl ...`):
| set | units | GB/token | KL | top-1 | gate |
|---|---|---|---|---|---|
| greedy KL-sum<=0.002 | 29 | 9.441 | 0.0012 | 98.31% | pass |
| greedy KL-sum<=0.003 | 37 | 9.347 | 0.0022 | 98.09% | pass |
| **threshold single-KL<=0.0003 (d1)** | 65 | **9.164** | 0.0040 | 98.11% | **pass** |
| threshold <=0.0005 | 78 | 8.938 | 0.0084 | 96.27% | FAIL |
Top-1 >= 98% is the binding constraint (any perturbation flips ~1% of positions; bf16 activations alone
flip 1.3%), so the gate admits only ~6% byte reduction.

### Winner: d1 = 46 latent projections (layers 30-87) BF16->FP8 + 7 mamba in_proj + 12 mamba out_proj
(layers 53-86) FP8->NVFP4. 9.766 -> 9.164 GB/token (-6.2%). Rules: weights/variants/d1.rules.
- Converter emits it: `NM5_REQUANT=@weights/variants/d1.rules uv run --python 3.13 --with numpy
  weights/convert.py convert models/nemotron-nvfp4 models/packed-d1/model.bin` -> 74.392 GB, verify OK
  (320 tensors), `weights/check_requant.py` 65 requantised tensors rel RMS 0.026-0.094. Built at
  models/packed-d1/ (config.json copied). Same names; engine picks kernel by `fmt` (latent now f8_e4m3).
- MLX speed (`eval_variants.py bench weights/variants/d1.json`, GPU, 128-token prompt, 128 greedy tokens,
  3 interleaved reps, same process): mlx-q8 31.85 -> 36.10 tok/s median (**+13.3%**). Part of the gain is
  MLX's slow unquantised bf16 M=1 matmul for the latent projections, not bytes alone. Upper bound with all
  mamba NVFP4 + all latent 8-bit (fails gate): 45.5 tok/s (+43.7%) (weights/results/bench.jsonl).
- Gate caveat: d1 uses 80% of the KL budget with fp32 activations; with bf16 activations (MLX speed path)
  the combined error will exceed the gate (bf16 acts alone = KL 0.0044). Engines that keep fp32
  activations keep the pass.

### Expert usage, computer-use prompts (`weights/expert_profile.py`, 20 screen+task prompts, 3372 tokens)
Screens are accessibility-tree text: the MLX reference has no vision tower, so no screenshots were run.
Routing is broad: 90% of routing mass needs 298/512 experts per layer (99%: 444); only 5.2 experts/layer
never selected (0-31). Pruning is not a lever (and would not cut bytes/token, only resident memory);
no merge candidates pursued. Counts: weights/results/expert_usage.npz.
For A: please consider the eval gate's sensitivity: 8 prompts / 535 positions; one near-tie position can
dominate mean KL (kl_max up to 2.9 nats from one layer swap).
