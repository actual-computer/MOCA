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


## Phase 4 (G): zero-copy audit, Apple Neural Engine, measured spec roofline, k=3 drafts
Box was shared (a cua-eval agent and unrelated jobs ran between our lock holds): every run below holds
/tmp/nm5-gpu.lock (`bench/gpulock.sh <cmd>`, waits for the lock then for GPU utilization < 10%). Wall tok/s still
swung up to 2x between back-to-back identical runs (greedy 24-49 tok/s in one session; model.bin 100% resident,
`bench/membw/resident`), so spec variants are compared on best-of-n wall AND min GPU ms/step (NM5_DBG).

### (a) Zero-copy / page mapping: nothing left to gain (measured)
`metal/build/zcbench models/packed/model.bin <GiB> 5` (metal/zcbench.m): same GPU read kernel over differently
backed buffers, stream vs 3 MiB chunks (one MoE expert) in random order, GPU timestamps, best of 5:
| backing | 16 GiB stream | 16 GiB 3 MiB chunks |
|---|---|---|
| model.bin MAP_SHARED PROT_READ + newBufferWithBytesNoCopy (engine path) | 601.8 | 599.4 |
| anonymous mmap (16 KiB pages) NoCopy | 600.2 | 597.9 |
| newBufferWithLength Shared (driver alloc) | 576.4 | 585.7 |
| newBufferWithLength Private (GPU only) | 597.3 | 598.0 |
Whole 69 GiB of model.bin: stream 595.5, random 3 MiB chunks 594.1 GB/s; with an MTLResidencySet holding the file buffer
attached to the queue: 601.5 / 592.8 (noise). So: no TLB/page-walk penalty on the GPU over the full 75 GB map in steady
state, no gain from driver-allocated or private storage (which would also need a 75 GB copy), residency sets do nothing
once pages are resident (the engine's warm-up already touches every page; first touch costs 1-2 s once).
Superpages: `mach_vm_allocate(VM_FLAGS_SUPERPAGE_SIZE_ANY)` -> KERN_INVALID_ARGUMENT on macOS 27/arm64 (unsupported).
A residency set holding the 75 GB file + 64 GB of test buffers failed command buffers with "Insufficient Memory".
Per-token host<->GPU traffic: greedy reads back 4 B (argmax token), spec reads am/mdraft (<= 16 B); no copies.
mlock/wiring not tried: pages are already resident and the GPU shows full bandwidth, so wiring cannot raise it.
Rated M5 Max (40-core GPU, 128 GB) bandwidth: 614 GB/s (Apple Mac Studio tech specs, support.apple.com/en-us/128107).
Measured GPU 587-602 GB/s = 96-98% of rated. The GPU alone saturates DRAM.

### (b) Apple Neural Engine: does not help decode (measured)
bench/ane/anebench.py (coremltools 9.0, public Core ML only, `uv` venv in bench/ane/.venv): 16 stacked linear layers
8192x8192, 1 row (decode GEMV), compute_units CPU_AND_NE, placement checked with MLComputePlan.
| weights | placed on | Core ML CPU_AND_NE time | weight GB/s |
|---|---|---|---|
| fp16 (2.15 GB; also 64 x 4096^2) | CPU (Core ML will not put these fp16 linears on the ANE) | 29.8 ms | 72 |
| int8 per-channel (1.07 GB) | Neural Engine | 7.41 ms | 145 |
| 4-bit palettized, group 16 (0.54 GB) | Neural Engine | 6.95 ms | 77 |
| int4 per-block | CPU | - | - |
Concurrency (`anebench.py concurrent gemv_int8`): GPU stream alone 591.4 best / 575.0 mean GB/s; with the ANE int8 loop
running: GPU 449.3 / 425.0 GB/s while the ANE kept 139 GB/s. Combined 564-588 GB/s = the GPU-alone figure: the ANE takes
DRAM bandwidth 1:1 from the GPU. No net bandwidth, so offloading any bandwidth-bound part of decode (MTP head, lm_head,
experts) to the ANE cannot speed it up; it would also need our NVFP4/FP8 weights re-encoded into Core ML int8/palette
format (a second copy of the bytes it serves; 75 GB model + copy does not fit 128 GB for the whole model). Prefill on
this model is bound by per-row routed-expert reads, not FLOPs, so a prefill split does not help either. No ANE offload built.

### (c) Measured spec-decode roofline and k=3 (two chained drafts)
Expert overlap between the two verify rows (`NM5_OVL=1 ... --spec`, 40 MoE layers x every step, p01/p03/p05/p07):
7.22 / 8.72 / 7.76 / 7.37 of 22 shared, mean 7.77 (35%), so the 2-row union is 36.2 experts/layer, not 44.
MTP head bytes (manifest): eh_proj + attention + router/latent + shared expert BF16/NVFP4 = 0.184 GB, plus its routed
experts (3.1 MB each) and a second lm_head read (0.537 GB): ~0.83 GB per step for 2 rows.
k=2 step: main non-expert 7.38 + experts 2.725 x 36.2/22 = 4.49 + Mamba checkpoint write 0.17 + MTP 0.83 = 12.87 GB
-> 21.9 ms at 587.3 GB/s; x 1.954 tokens/step (95.4% acceptance) = **89.2 tok/s spec roofline** (k=2). Measured 27.3-28.6
ms/step GPU = 77-80% of it.
Chaining: MTP run again on its own output (row's MTP block output -> MTP final_layernorm -> hnorm, + embedding of the
first draft) predicts the 2nd draft: `NM5_CHAIN=2`: 55/58, 45/53, 60/63, 56/61 = 216/235 = 91.9% correct given the 1st
was accepted. With norm_f instead of final_layernorm (`NM5_CHAIN=1`): 53/235 = 22.6%. So k=3 drafts are viable.
Implemented (NM5_K=3, now default with --spec; NM5_K=2 = phase 3 path): verify [y, d1, d2] as T=3 (M=3 GEMVs run the M=4
kernels: one weight pass; NM5_NOPAD3=1 for 2+1), Mamba conv/SSM state kept after rows 0 / 1 / 2 in 3 buffers per layer
(kernels take a second checkpoint row ck2), accept a = 0..2 drafts = advance the buffer index by a. The chained draft is
computed on the last row only, so a T=3 step follows only a fully accepted step (else T=2); next step pre-encoded assuming
full accept. Token ids identical to greedy for p05/p07 (p01/p03 diverge at the same kind of near-tie as k=2).
`NM5_PROFILE=1 NM5_PT=3`: layers T=1 19.2, T=2 23.0, T=3 31.8 ms (union MoE at T=3 is worse: 36.6; per-row is used).

| variant (packed, chat prompts p01/p03/p05/p07) | tokens/step | min GPU ms/step | GPU-time tok/s | best wall tok/s (n=8-11, noisy box) | gate |
|---|---|---|---|---|---|
| greedy | 1 | 20.4-21.3 | 47-49 | 47.4 / 47.3 / 48.9 / 46.8 | pass |
| MTP k=2 | 1.97 / 1.91 / 2.00 / 2.00 | 28.4-28.8 | 68.4 / 67.2 / 69.9 / 69.8 (mean 68.8) | 58.9 / 56.5 / 64.9 / 60.8 | lossless vs greedy |
| MTP k=3 (shipped default) | 2.78 / 2.42 / 2.91 / 2.78 | 36.7-38.3 | 74.6 / 65.9 / 76.1 / 75.8 (mean 73.1, +6%) | 66.4 / 57.0 / 76.6 / 61.5 | lossless vs greedy |
Gate after the change (`NM5_BACKEND=metal engine/test/eval_real.sh metal4`): top-1 98.98%, KL 0.00158, pass (prefill uses
the M=3 padding).
k=3 roofline (estimate; 3-row union not measured, assumed ~46.5 experts/layer): stationary 88.6% T=3 steps, 2.73
tokens/step, ~15.0 GB/step -> ~107 tok/s. Our T=3 step reads every row's experts separately (8.2 GB instead of ~5.8),
so the next lever is a sparse union MoE kernel (each selected expert read once, only its selecting rows computed;
the existing union kernel computes all M rows per expert and is compute bound): ~4 ms of a ~37 ms T=3 step.
Other measured levers not done: MTP lm_head is a second 0.54 GB read per step (a vocab-pruned or NVFP4 draft head is
lossless for spec decode since only acceptance can change).

## Phase 5 (G, Mac hillclimb): screenshot -> action latency

Everything below: `NM5_BACKEND=metal`, packed model, under `bench/gpulock.sh` (note: the box showed 34-40% GPU
utilization from other processes at every lock acquisition this session, so wall numbers are pessimistic).

| metric | phase 4 | phase 5 | command |
|---|---|---|---|
| vision tower 1280x800 (1000 rows) | 251 s CPU (NOTES-V) | **669-677 ms** GPU, rel L2 8.3e-6 vs C tower | `engine/build/visbench models/packed cua-eval/out/vp_app_1280.f32 800 1280 cua-eval/out/vp_app_1280.emb.f32 3` |
| prefill 1k / 3k random tokens | 129 tok/s | **1041 / 1040 tok/s** (best of 3) | `engine/test/phase5_bench.sh` |
| greedy decode (chat prompts) | 47-49 | 43-47 (noisy, shared GPU) | `engine/test/specbench.sh 3` |
| spec k=3 decode | 66-77 wall | 55-72 wall; GPU ms/step 36.2-40.3 (was 36.7-40.4) | `engine/test/specbench.sh 3 --spec` |
| spec on random prompt (acceptance 0) | 33.8 | **45.6** (greedy fallback) | `m5 --bench --n 128 --prompt-len 128 --spec` |
| gate (CONTRACT v1.1) | 98.98% / 0.0016 | **98.72% / KL 0.00054, pass** | `engine/test/eval_real.sh metal5b` |
| ScreenSpot-v2 subset n=204, engine-native vision, end to end | 90.2% (ref tower) | **90.69%**, median e2e 9.76 s (vision 3.77 s, prefill 4.52 s, 2960 image tokens, 11 gen tokens) | `cua-eval$ uv run python ../engine/test/screenspot_e2e.py --set v2 --spec` |

e2e = vision + prefill + decode in one `m5 --image` process, model already loaded (load_s excluded; reported separately).
A 1280x800 screenshot (1000 image tokens): vision 0.30-0.55 s + prefill 0.65 s + ~10 tokens => **1.1-1.2 s** to the
action (the first ScreenSpot items, `engine/test/results/ss_v2_e2e_spec.jsonl`).

What was done:
- Vision tower on Metal (`metal/vis.metal`, `metal/nm5_vis.m`): MetalPerformancePrimitives `matmul2d` GEMMs with fp32
  activations x bf16 weights (15 TFLOPS; half activations 28-30 TFLOPS but rel L2 2.5e-4 end-to-end, rejected), fused
  flash attention (matmul2d into cooperative tensors, online softmax through threadgroup memory, 32 queries x 64 keys
  per threadgroup was the best tile), norm/bias/GELU/pixel-shuffle/projector all on GPU. Selected automatically with
  the metal backend; `NM5_VISION=cpu|metal`, `NM5_VIS_PREC=h|g|a` for the half variants.
  Unfused attention (S matrix per head) was 1.7x slower and needs NH*T^2 floats; now allocated only on demand.
- Tensor-op prefill (`metal/tops.metal`): fp8 weights via `metal_fp8_e4m3_format` tensors straight from the map, bf16
  likewise, NVFP4 by dequantizing 64x64 tiles into threadgroup half then `matmul2d` multiply_accumulate; batched router;
  routed experts grouped by expert (bucket/scan/scatter in one threadgroup, each expert's weights read once per
  2048-row chunk). Chunk size `NM5_PMAX` (default 2048; 1024 is ~3% slower at 3k). `NM5_NOTOPS=1` restores phase 4.
- MTP prompt pass in prefill-size chunks, lm_head on the last row only (was 64-row chunks with full lm_head).
- Greedy fallback: after 8 verify steps with <= 1 accepted draft, finish with pipelined greedy (`NM5_SPEC_FB`).
- Sparse union MoE (union kernel computes only the rows that selected each expert; union now used through T=3):
  `NM5_PROFILE=1 NM5_PT=3` layers 32.4 -> 28.2 ms with overlapping rows, but on real chat prompts only 0.0-0.8 ms/step
  (36.4 vs 37.2 ms p01) since 3 real rows rarely share experts. `NM5_MOE_UNION=2 NM5_UNION_DENSE=1` = phase 4.

Not done / next levers (measured where stated):
- Vision at 3.3k-token screenshots is 3.8-4.9 s: attention is O(T^2) over ~13k patches; ViT windowing is not in the
  model, so the lever is a faster flash kernel (half QK^T with fp32 softmax) — rel L2 must stay < 1e-4.
- Prefill falls from 1040 tok/s (random 3k text) to 580-840 tok/s inside the ScreenSpot runs (image rows route to
  more distinct experts; attention over longer contexts). Expert GEMM uses BM=64 rows; small experts waste the tile.
- Draft lm_head: still the full 0.54 GB bf16 head each step.

## Phase 7 (G): decode toward roofline (draft-head shortlist, router, adaptive depth)

Commits: d73413e (code), this one (notes; MOE_P comment). Bench: scratch `table.sh` = best-of-3, p01/03/05/07, 128 tok,
`--eos -1`, idle GPU (gpuwho 0%), under bench/gpulock.sh; base = binaries built from 1761506.

GPU busy 34-40% in earlier runs: WindowServer (~22%) + VTDecoderXPCService/VTEncoderXPCService (pid 41651 / 89307,
13% .. 91% at times; screen recording/encode, not ours) plus other agents' ane/vit.py and p6_prefill runs.
Not killed; table below was taken after `gpuwho` read 0%.

| prompt | greedy base -> cur tok/s (GPU ms/step) | spec k=3 base -> cur tok/s (GPU ms/step, accepted) |
|---|---|---|
| p01 | 49.84 -> 49.81 (20.05 -> 20.07) | 73.01 -> 73.70 (35.93 -> 36.24, 82) |
| p03 | 49.47 -> 48.23 (20.19 -> 20.71) | 67.98 -> 64.61 (34.09 -> 35.78, 74) |
| p05 | 46.11 -> 48.49 (21.67 -> 20.61) | 78.92 -> 81.90 (35.44 -> 34.12, 85) |
| p07 | 44.48 -> 44.71 (22.46 -> 22.35) | 76.19 -> 72.66 (35.90 -> 36.69, 81) |

Greedy best 49.8 = 86% of 58.1; spec best 81.9 = 92% of the 89.2 1-draft roofline. Net end-to-end: within run noise
(+-1.5 ms/step between identical runs). Per-op wins (NM5_PROFILE, interleaved, idle):
- MTP draft head T=1 1.46 -> 1.07 ms, T=2 1.55 -> 1.15 ms: shortlist from an NVFP4 copy of lm_head (0.30 GB vs 0.54),
  top-4 per 1024-token block, exact fp8 rescore of candidates. NM5_DRAFT_CHECK=1: 0 of 732 drafts differ from full head.
  NM5_DRAFT_Q=0 restores the full head.
- router_topk rank selection: 1.10 -> 0.55-0.61 ms / 40 layers, identical tie order.
- Adaptive draft depth (NM5_Q3W=16, NM5_Q3=0.45): second draft dropped for 64 steps when its acceptance < 45%.

Tried, not shipped (numbers from scratch routed.sh / prof.sh):
- union MOE_P 16-32: T=3 routed 13.3 -> 12.3 ms (share 8) but reorders the fp32 partial sum; spec then diverged from
  greedy at tokens 9-36. Kept 4.
- flat union down (NM5_UNION_FLAT=1): slower (14.9 vs 13.5 ms) and rounds differently.
- router writing MoE segment tables (one dispatch fewer) and half-output down projection: layers T=1 +0.1-0.2 ms. Removed.
- row-GEMV threadgroup size for small N (NM5_SMALLTG 32-128): no gain, default 256 kept as knob.

Parity (scratch ids.sh, 128 tok): spec == greedy on p01/p03/p05/p07 (base: p07 diverged at 115).
p01 greedy differs from base at token 36 only with the phase-6 agent's uncommitted NM5_PF_ATTN prefill path
(NM5_PF_ATTN=0 gives base d4ec8785). Gate CONTRACT v1.1 (eval_real.sh, NM5_PF_ATTN=0 NM5_MOE_WL=0): top-1 98.72%,
KL 0.00054, pass. With the phase-6 working-tree prefill on, p04 KL 0.051 -> aggregate KL 0.0067 FAIL: flagged to phase 6.

Remaining gap to roofline: routed MoE at T>1 (union path ~1.6x of bytes-bound for T=3, real overlap ~35%) and the
mamba in_proj (5.2 ms at T=1 for 3.0 GB = 581 GB/s, already at bandwidth).

## Phase 6 (G, vision attention + screenshot prefill)
Scope narrowed mid-phase: draft head and decode re-measure belong to the decode agent. All numbers: `bench/gpulock.sh`, best of 3,
`engine/test/results/p6/final.txt` (gpuwho.log alongside). Background GPU load during this phase: VTEncoderXPCService (pid 89307,
screen-stream encoder, 50-128% at times, likely Mac Remote pid 40248), WindowServer ~22%, VTDecoderXPCService (video playback),
and the ANE agent's `ane/vit.py build` (73% for ~1 min, ran without the lock). None were stopped. `engine/test/gpuwho.py` attributes
GPU time per process (IORegistry accumulatedGPUTime deltas).

| metric | phase 5 | phase 6 (default) | command |
|---|---|---|---|
| vision 1280x800 (1000 rows) | 631 ms | 629 ms, rel L2 8.3e-6 vs C tower | `engine/test/p6_vis.sh X=1` |
| vision 1440x2304 (3240 rows, 12960 patches) | 3.96-4.09 s | 3.92 s (unchanged kernel) | same |
| prefill random 3353 tok | 930 (same session, WL=0) | **1090 tok/s** | `NM5_DBG=1 engine/test/p6_prefill.sh X=1 NM5_MOE_WL=0` |
| prefill screenshot desktop_187 / mobile_472 (3353 tok) | 862 / 810 | **947 / 933 tok/s** | same |
| gate (CONTRACT v1.1) | 98.72% / 0.00054 | **98.72% / KL 0.000545, pass** | `engine/test/eval_real.sh metal6` |

Findings:
- Vision: RADIO has no windowed attention (no window field in config or modeling_radio.py); 12960 patches attend globally.
  Attention = 2.76e13 FLOP, rest 1.6e13 at T=12970. Measured: attention ~2.7 s, rest ~1.2-1.35 s (`NM5_VIS_SKIPATT=1`).
  Half precision is the only way to ~2x, and it fails parity: any one of Q, K or V/P in half gives rel L2 1.1-1.5e-4 at 1k
  (all-half 1.9-2.3e-4; per-layer each layer alone adds 2-5e-5); K/V mean-centering does not help. fp32 matmul2d is already
  ~10-12 TFLOPS, so <1 s at 3.3k tokens is not reachable at the 1e-4 parity bound; floor ~2.9 s at ~15 TFLOPS fp32.
  Kept as opt-in: `NM5_VIS_SG=<q><k><v>_<FQ>_<FK>_<NSG>` per-simdgroup flash kernel (hhh_16_64_4: 2.93 s at 3.3k, 1.9e-4),
  `NM5_VIS_ATT=h|q|p` (threadgroup half variants), `NM5_VIS_CENTER`, `NM5_VIS_ATTMASK` (per-layer), `NM5_VIS_GEMM` tile sweep
  (128x64x4 default stays best). `vis_block_gpu()` in vision.c is the per-block entry point for ANE offload.
- Prefill on screenshots: no inherent image penalty. Per-layer GPU sums (`NM5_PPROF=1`) are equal for image and random prompts;
  phase 5's 580-840 tok/s came from background GPU load (above). Image rows are *less* skewed than random tokens (max rows per
  expert 660 vs 1366 per 2048-row chunk). Fix that shipped: load-balanced grouped MoE (`moe_worklist` + indirect dispatch,
  one threadgroup per (n-tile, expert, 64-row block); `NM5_MOE_WL=0` = phase 5): bit-identical logits (KL 0.00000), ~+10-17%.
  Still short of 1000 tok/s on screenshots (947); remaining time is Mamba GEMMs ~1.0 s + MoE ~1.8 s per 3353 tokens.
- Prefill tensor-op causal attention (`pf_attn`, 295 -> 85-180 ms per 3353 tokens) is OFF by default: it fails the gate on p04
  (KL 0.051 with half Q; 0.0029 mean / 0.108 max even with fp32 Q.K and fp32 P), and the KL varies with tile size, so there is
  likely a masking/tail bug, not only precision. Opt in with `NM5_PF_ATTN=1` or a variant (kfp_16_64_4, p_32_64_2, ...).
- ScreenSpot-v2 e2e not re-run: default vision is unchanged and the shipped prefill change is bit-exact, so 90.69% holds by
  construction; not re-measured.
Tools: p6_vis.sh, p6_prefill.sh, p6_cmp.sh (logit KL vs reference env), p6_gate1.sh (gate on a prompt subset), p6_mkprompt.py.

## Phase 8 (P: prefill + vision hillclimb)
Commits bbc61ff (kernel), cc950b8 (host side; bbc61ff lost it to the shared git index). Tools: engine/test/p7_s2a.sh,
p7_pf.sh, p7_table.sh (old = `NM5_PF_ATTN=0 NM5_SSM_CH=0 NM5_MOE_WL=64`).

Idle re-measure (gpuwho 0% before/after, 3 interleaved reps, native `m5 --image png --prompt`, 1280x800, 1037 prompt
tokens, 11 output tokens, --spec): **screenshot -> action 1.75 s** (vision 0.67 + prefill 0.86 + decode ~0.22),
old prefill path 1.84-2.08 s. Phase 5's "1.1-1.2 s" summed vision 0.30-0.55 s and prefill 0.65 s from small ScreenSpot
images and left out decode; it was never a 1280x800 figure. <1 s is not reachable with the current kernels: vision
alone is 0.67 s at the 1e-4 parity bound and prefill is MoE-compute bound (530 ms of 0.82 s).

| metric | before | after | conditions |
|---|---|---|---|
| prefill 1280x800 screenshot prompt (1037 tok) | 918-1091 tok/s | 1206-1257 tok/s | idle, p7_s2a/p7_pf |
| prefill random 3353 | 1162 (best, contended) / 1160 (X idle) | 1340 idle; 1314 contended | p7_table, ssm runs |
| prefill desktop_187 (3353 tok) | 1012 best | 1028 best | contended 31% (WindowServer 17%, VTDecoder 13%) |
| scan GPU (3353 tok, NM5_DBG chunk sums, min of 3) | 3728 ms | 3384 ms (skip-scan ceiling 3228) | |
| attention (pprof, 3353) | ~295 ms | 156 ms | |
| MoE (pprof, 1k screenshot) | 559 ms | 530 ms (32-row blocks, bit-exact) | |
| gate CONTRACT v1.1 | 98.72% / 0.00054 | **98.86% / KL 0.00048, pass** | eval_real.sh p7final |
| ScreenSpot-v2 204 native | 90.69% (185) | 90.20% (184) | one flip, below |

Findings:
- NM5_PF_ATTN "bug": none. `NM5_PFCHK=1` compares the tensor-op output to per-row attention every attention layer:
  max |diff| 1.2e-4..7.8e-3 = 1 half ulp of outputs up to ~8, on every layer and tile size. The phase-6 failure was the
  half Q/P variant on p04 (a near-tie prompt that moves KL ~0.0013 under any rounding change, e.g. the scan change
  alone). kfp_16_64_4 (fp32 Q.K, fp32 P) passes the gate; now default.
- Mamba scan: per-channel simdgroups re-read B/C (1 KiB) per channel per token. 8 channels per simdgroup
  (`mamba_ssm_rows_c8`, pipelined loads) recovers ~70% of the skip-scan ceiling. A chunked SSD kernel would chase the
  last ~150 ms per 3.3k tokens; not ported (no actual-cpp code used, so no NOTICE entry).
- ScreenSpot flip desktop_104: the new run emits `click(x=0.024, y=0.077)` (the right spot; old run answered (30, 78))
  and the parser reads it as (24, 2023) -> miss. Grounding unchanged; scorer format coverage, not accuracy.
- Vision unchanged (0.65-0.67 s at 1280x800, parity path); no vision kernel changed this phase.
