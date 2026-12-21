# NOTES-G (metal/) — Metal GPU decode kernels + C shim

Status: all decode ops on the GPU, numerically checked, full 88-layer token simulated at real shapes:
**49.5 tok/s GPU time (20.2 ms/token, 85.1% of the 587 GB/s roofline; 46.6 tok/s wall incl. encode)**
vs MLX q8 baseline 31.8 tok/s. Synthetic weights, so this is a speed number, not an end-to-end claim;
the real-model number comes from E's engine/metal_fwd.c (NM5_BACKEND=metal) once model.bin exists.

Build/run: `cd metal && make` then from repo root:
- `metal/build/mbench check` — correctness vs scalar C refs (all 8 pass: nvfp4 2.3e-7, fp8 1.6e-7, bf16 1.1e-7,
  moe 8.8e-7, mamba y/S 2.5e-7/8.2e-8, attn 2.1e-4 (fp16 KV), router exact).
- `metal/build/mbench all 20` — per-kernel GB/s. `metal/build/tokbench 30 4096` — full token.
- `metal/build/filewrap <file>` — zero-copy wrap of a PROT_READ MAP_SHARED file mapping + GEMV check.

## Per-kernel bandwidth (`metal/build/mbench all 20`, best of 20; machine shared with other agents, load ~6-10)
Distinct weights spanning >2 GB per measurement (no SLC reuse), one command buffer, GPU timestamps.
| kernel (shape, count) | GB/s | % of 587 |
|---|---|---|
| fp8 in_proj 18560x4096 x40 | 539-575 | 92-98 |
| fp8 out_proj 4096x8192 x120 | 497-533 | 85-91 |
| fp8 lm_head 131072x4096 x8 | 558-593 | 95-101 |
| nvfp4 131072x4096 x12 (kernel ceiling) | 562-567 | 96-97 |
| nvfp4 shared-up 5376x4096 x160 (12 MB each, dependent) | 437-459 | 75-78 |
| MoE 22/512 experts x40 layers (GPU-routed up+down) | 540-555 | 92-95 |
| bf16 fc1 1024x4096 / fc2 4096x1024 | 495-513 | 84-87 |
| bf16 router gate 512x4096 (4 MB) | 438-457 | 75-78 |
| Mamba2 SSM step x40 (state r+w) | 456-499 | 78-85 |
| GQA attention ctx 4096 x8 (fp16 KV, 33.6 MB) | 89 | 15 (latency bound: 47 us/layer) |
| dependent tiny dispatch (barrier cost) | 1.0-1.9 us each | |
The <85% entries are small (4-12 MB) dispatches that are each followed by a barrier; the same kernel
on a large matrix runs at 96%, so the loss is drain/ramp per dependent dispatch, not the inner loop.

Full token (`metal/build/tokbench 30 4096`): 746 dispatches, 609 barriers per token.
Per layer type (`NM5_ONLY=M|E|A|L`): mamba 40 layers 9.95 ms (474 GB/s), MoE 40 layers 9.16 ms
(497 GB/s, with the wave ordering below), attention 8 layers 1.65 ms, lm_head 1.13 ms.

## Layouts (no converter change needed)
- NVFP4: D's nvfp4_t16x64 as is. One threadgroup per 16-row block, 8 simdgroups split the K tiles;
  lane l reads row l>>1, 16 B half l&1 of a 576 B tile (32 lanes = the 512 nibble bytes, coalesced) + its
  2 scale bytes. e2m1 -> half by bit placement ((c&7)<<9 | sign<<15 = value*2^-14), e4m3 -> half by
  ((b&0x7f)<<7 | sign) = value*2^-8; constants folded into the final multiply. fp32 accumulate.
- FP8 / BF16: row-major as shipped; simdgroup per 2 rows, 16 B per lane per step.
- Activations into GEMVs are fp16 (written by rmsnorm_h / HALF_OUT epilogues); accumulation fp32.
  Caveat: relu2 outputs > 65504 would overflow fp16 (|u| > 256 before relu2); not seen in synthetic data,
  A's eval on real weights decides.
- KV cache fp16 [kv_head][ctx][128] on the GPU (CONTRACT allows bf16/fp16 first; FP8 KV later).

## Shim (metal/nm5_metal.h)
- `nm5_mtl_wrap(map, bytes)`: newBufferWithBytesNoCopy over the model mmap. maxBufferLength is 86.6 GB
  here, so the 75 GB map is one buffer; larger maps are wrapped as overlapping chunks. A read-only
  MAP_SHARED file mapping works: 2.87 GB shard wrapped in 0.1 ms, GEMV 593 GB/s warm, first use 1.25-1.6 s
  wall (residency), rel err 1.4e-7 (`filewrap models/nemotron-nvfp4/model-00001-of-00088.safetensors`).
- One command buffer per token, one *concurrent* compute encoder; the shim tracks read/write byte ranges
  of each op and inserts a buffer barrier only on a RAW/WAR/WAW hazard with an un-barriered op. So
  independent ops issued back to back overlap. No per-op CPU sync.
- MoE without CPU round trip: `nm5_mtl_router` (sigmoid, top-k of s+bias, normalize*scale) writes idx/wt
  on the GPU; `nm5_mtl_moe_gpu` turns them into segment tables (kernel moe_segs) from a per-layer
  expert table tab[e] = {up off, down off}, gs[e] = {up, down global scale}, then runs up (22 groups,
  relu2 -> fp16) and down (one group summing 22 segments x 42 tiles, weights folded into the segment scale).

## For E / C (engine/metal_fwd.c review)
- Issue MoE ops in wave order: gate, fc1, shared-up, router, shared-down, moe_gpu, f32_to_h, fc2.
  With the hazard tracker that overlaps gate/fc1/shared-up and router/shared-down: MoE 40 layers
  9.61 -> 9.16 ms, full token 21.0 -> 20.2 ms (tokbench). Use a second latent buffer for f32_to_h(r)
  (reusing G.lat forces a WAR barrier against fc1/moe up).
- Dispatch on tensor fmt, not layer type (D's requant variants: mamba in/out or lm_head as NVFP4 cut
  ~2.2 GB/token): nvfp4 -> nm5_mtl_nvfp4, fp8 -> nm5_mtl_fp8, bf16 -> nm5_mtl_bf16.
- Spec decode: GPU SSM/conv/KV state is not checkpointed yet; T=2 verify with rollback needs a state copy
  (4.5 MB/layer x40; a blit or a ssm kernel variant writing to a shadow state). Until then use --spec off.
- Next GPU win (not done): GPU argmax + embedding gather so token t+1 is encoded while t runs (removes
  the ~1.2 ms/token encode+wait gap between GPU 20.2 ms and wall 21.5 ms).

## Not done / open
- Attention is latency bound (47 us/layer at ctx 4096, 0.4 ms/token); simdgroup-matrix QK/PV would help
  at long context only.
- Mamba chain (rmsnorm -> in_proj -> conv -> ssm -> gnorm -> out_proj) has 5 dependent barriers per layer;
  fusing conv into ssm (ring-buffer conv state) and the group norm into out_proj would save ~0.3-0.5 ms.
- No real-weight end-to-end number from me: model.bin (D's converter output) does not exist yet.

## Phase 3 (Metal path owner: metal/ + engine/metal_fwd.c) — real weights, models/packed unless noted
Commands: `cd metal && make; cd engine && make METAL=1`; speed `NM5_BACKEND=metal bench/run.sh m5 --n 128 --prompt-len 128
--model models/packed --eos -1 [--spec]`; MTP on chat prompts `NM5_BACKEND=metal engine/m5 --model models/packed
--prompt-ids eval/cand/metal3/pNN.ids --n 128 --eos -1 --bench --spec`; gate `NM5_BACKEND=metal engine/test/eval_real.sh <name>`
(M5_MODEL=models/packed-d1 for d1). Best of 3, GPU checked idle (ioreg Device Utilization) before each run.

| variant | decode tok/s | effective tok/s with MTP (chat prompts p01/p03/p05/p07) | prefill tok/s | % GPU roofline (decode) | gate v1.1 |
|---|---|---|---|---|---|
| phase 2 baseline (E) | 46.1 | - | 37.7 | 79.3% of 58.1 | pass 98.83% / 0.0022 |
| packed (phase 3) | 49.96 | 69.4 / 68.1 / 70.5 / 70.5 (mean 69.6 = 120% of 58.1) | 130.2 | 86.0% of 58.1 | pass 98.98% / 0.00158 |
| packed-d1 | 52.55 | 73.1 (p05) / 73.2 (p07) | 130.9 | 85.1% of 61.8 (9.51 GB/token) | FAIL 97.90% / 0.00509 |
MTP acceptance (packed): 62/65, 60/67, 63/64, 63/64 = 248/260 drafts (95.4%); spec tokens == greedy for p05/p07
(128 tok); p01/p03 diverge at a near-tie (top-2 gap 0.003 / 0.2 logits, T=2 vs T=1 rounding). Random-token
prompt (bench/run.sh --spec): the model loops on one token, MTP never predicts it, 0/127 accepted -> 33.8 tok/s
(spec costs ~1.4x a T=1 step). Spec is greedy-only (`--temp > 0` disables it on Metal).
vs MLX q8 31.8: greedy 1.57x, MTP 2.19x.

What changed (measured with NM5_PROFILE=1, GPU ms, min of 5):
- Multi-row kernels (M=2/4/8/16 templates of fp8/bf16/nvfp4 GEMV, rows share one weight pass): layers T=1 18.8 ms,
  T=2 23.4 ms (+24% for 2 rows), T=8 58 ms synthetic / 61 ms real tokens. M=16 measured slower than 2 x M=8.
- Mamba conv/SSM over T rows with state in registers; SSM/conv state double-buffered per layer: T=2 verify writes
  the after-row-0 state in place (checkpoint) and the final state to the other buffer; accept = flip a pointer,
  reject = keep (no copy). mamba T=2 10.0 vs T=1 9.4 ms.
- Routed MoE: per row for T>2 (union of rows' experts in one M-row segmented kernel was compute bound: 95 vs 61
  ms per 8-row chunk); union kernel (each selected expert read once, down split into 4 partial groups) for T=2
  (equal to per-row on real tokens: consecutive tokens share few experts). moe T=2 13.7 vs T=1 9.1 ms.
- G's requests: wave-ordered MoE ops, separate latent buffer for fc2 input, GEMV dispatch on tensor fmt.
- Greedy decode: GPU argmax + embedding gather; token t+1 encoded and committed before t is waited on
  (wall 20.0 ms = GPU 20.0 ms/step, the ~1.2 ms encode gap is gone): 46.1 -> 49.96 tok/s.
- MTP on GPU: one command buffer = embed [y, d] -> 88 layers T=2 -> lm_head 2 rows -> argmax -> MTP head on both
  rows (row 0 serves reject, rows 0-1 accept) -> draft argmax. Next step encoded (assuming accept) while the
  current runs; dropped and re-encoded on reject. GPU 27.3 ms/step for 1.95 tokens.
- Prefill: chunks of 8 rows, chunk c+1 encoded while c runs, warm-up pass at init (0.4 s, not in prefill time).
- Accuracy: the router gate now reads fp32 activations (bf16_gemv_xf). Top-k expert choice is discrete, and fp16
  router input was the main error source: TMAX=1 path KL 0.0056 (FAIL) -> 0.00056; batched path 0.0041 -> 0.0016.
  fp16 relu2 activations (shared + routed hidden): max |v| = 4772 over all 8 eval prompts (`NM5_OVF=1`), 13.7x below
  the fp16 limit.
- d1: +5.2% decode, +3.8% MTP, but with fp16 GEMV activations it fails the gate (D measured 0.0040 with fp32
  activations; our activation rounding adds ~0.001). Do not ship d1 on Metal.

Not done / measured as small:
- Conv-into-SSM and group-norm-into-out_proj fusion: upper bound by skipping both kernels (wrong output, timing
  only, NM5_SKIP_CONV/NM5_SKIP_GN) = 0.26 ms of 18.8 ms (1.4%); not implemented.
- Shared-expert/router small-matrix kernels with fewer barriers: not done.
- Simdgroup-matrix GEMM prefill: not done; prefill is bound by per-row routed experts (2.7 GB/token).
- Spec worst case (degenerate loops): no adaptive fallback to greedy yet (MTP KV would need the skipped pairs).
Knobs: NM5_TMAX (prefill rows, default 8), NM5_MOE_UNION (max T for the union MoE, default 2), NM5_MOE_P,
NM5_GATE_H=1 (old fp16 router input), NM5_NOWARM, NM5_DBG (GPU ms/step), NM5_PROFILE (piece timings), NM5_OVF.
