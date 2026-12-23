---
name: apple-silicon-inference-engines
description: "Use when making a model run fast on a Mac near roofline."
version: 1.0.0
metadata:
  hermes:
    tags: [apple-silicon, metal, sme2, inference, roofline, mlx, assembly]
---

# Fast LLM/VLM inference on Apple Silicon

For requests like "run model X natively on my Mac near roofline" or "write an inference engine in
assembly for the M5". Decode is memory-bandwidth bound, so the whole job is measured against
`roofline tok/s = sustained bandwidth / bytes read per token`.

## Procedure

1. **Measure the roofline first, on both CPU and GPU.** Write a streaming-read benchmark for the
   CPU (NEON and SME loads, sweep thread counts) and a Metal one for the GPU, and compute bytes per
   token from the checkpoint (active weights per token, KV/SSM state at the bench context). On an
   M5 Max (128 GB) this measured CPU 266 GB/s vs GPU 587 GB/s, so the CPU ceiling was below an
   existing MLX run. Decide the backend from these numbers before anyone writes kernels.
2. **Get a native baseline and golden logits.** Check whether MLX/mlx-vlm, llama.cpp or the vendor
   supports the exact checkpoint (not a similarly named community conversion). If not, write a
   loader into MLX (NVFP4 and FP8 load natively) and an independent numpy fp32 forward to validate
   it. Golden logits = fp32 activations, exact weights, a few chat prompts plus greedy tokens.
3. **Fix an accuracy gate in a contract file** (e.g. mean KL <= 0.005 nats, top-1 >= 98%), set
   from the reference's own noise (bf16 activations alone flip ~1% of top-1). Every engine variant
   and every weight change is reported as (tok/s, % roofline, KL, top-1, pass/fail).
4. **Build the engine** small and portable (C), scalar/NEON first and verified against golden,
   then swap optimized kernels in one at a time with a gate check after each.
5. **Optimize in order of bytes, not of code**: the biggest-bytes matmuls first, then barriers and
   small ops, then speculative decoding (the model's own MTP head if it has one).

## Backend rules

- **"Raw assembly" means the CPU.** Apple's GPU ISA is undocumented; Metal Shading Language with
  simdgroup ops is the lowest practical GPU level. Say this to the user up front, keep the asm path
  as a deliverable, and let the measured roofline decide which path is the headline.
- **Metal**: one command buffer per token, no per-op CPU sync; barriers only where a dispatch
  touches memory another in-flight op uses (each dependent dispatch costs ~1-2 us, and hundreds per
  token add up). Wrap the mmapped weight file zero-copy with `newBufferWithBytesNoCopy` (one buffer
  can cover ~75 GB). Route MoE on the GPU so expert selection never round-trips to the CPU.
  Large GEMVs reach 92-98% of bandwidth; small matrices and attention are latency-bound.
  Do the argmax and next-token embedding on the GPU so token N+1 is encoded while N runs (removes
  the CPU encode gap). Keep the MoE router input in fp32: fp16 there flips expert choices and was
  the largest accuracy loss. Measure the ceiling of a fusion (skip the kernels, timing only) before
  writing it; small fusions were worth <1.5%.
- **SME2 on M-series CPUs**: one SME unit per cluster, saturated by ~2 threads; more threads on
  the same cluster just split it. Schedule ~2 SME threads per cluster and give the remaining cores
  NEON work. In SME2 multi-vector instructions single-vector operands must be z0-z15.
- **Thread count**: sweep it; using every core (18 on M5 Max) collapsed bandwidth, 16 was best.
- **Use a spinning thread pool, not GCD dispatch**, for per-layer parallel kernels: GCD dispatch
  overhead dominated small-layer decode (3x on the same kernels).
- **No hardware FP8 on Apple silicon**: FP8 weights must be widened in software, which makes FP8
  GEMV compute-bound on CPU; Metal handles it at bandwidth.
- Isolated CPU kernels can hit 200+ GB/s yet drop well below in a full 75 GB-model decode;
  suspect TLB/page walks over the huge mmap before blaming the kernels.

- **Zero-copy is already optimal**: a NoCopy-wrapped read-only file mmap streams at the same GB/s as
  driver-allocated Shared/Private buffers, also as random 3 MiB chunks over a 69 GiB span (no GPU
  TLB penalty with 16 KiB pages). Superpages are unsupported on arm64 macOS and MTLResidencySet adds
  nothing once pages are resident; warm every page once at init and stop there.
- **The ANE does not help bandwidth-bound decode** (say so up front when asked; measure GPU+ANE
  concurrent bandwidth with public Core ML only if the user wants proof): it shares DRAM 1:1 with the GPU (GPU stream 591
  -> 449 GB/s while an ANE int8 GEMV pulled 139 GB/s; sum unchanged), the GPU alone reaches ~96% of
  rated, Core ML places large fp16 linears on the CPU, and it needs its own int8/palette weight copy.
- **The ANE rarely wins compute-bound stages either** (ViT tower, prefill GEMMs), measured with public Core ML:
  - It does run concurrently with the GPU without slowing it (GPU ViT 652 -> 662 ms while the ANE looped), so it is
    genuinely extra compute, but only ~7.5 TFLOPS fp16 (12 with int8 weights) on 1x1-conv GEMMs vs 15-30 for MPP.
  - Attention is its weak spot: a ViT-H at 4010 tokens took 2.36 s (GPU 0.65 s), at 8170 tokens 26 s (superlinear).
    Query chunks of 512 were best; 1024 was 2.7x slower; keys-major softmax layout was slower.
  - ANE math is fp16 end to end: rel L2 5e-3 to 1.4e-2 for a whole ViT; even 38% of MLP rows on the ANE with an fp32
    residual gave 4.4e-3. Against a 1e-4 parity gate it is out before speed matters.
  - Layers are sequential, so a single-input split needs a GPU->ANE->GPU handoff per layer (Core ML floor ~0.26 ms
    per predict). Pipelining image N+1 does not exist in an agent loop (N+1 is captured after action N).
  - Check these three (speed ratio, parity, handoffs) with small benches before converting anything big.
  - Mechanics that work: MIL builder with [1, C, 1, T] activations and conv-1x1 linears puts every op on the ANE.
    Check placement with MLComputePlan. In C, wrap caller memory with `MLMultiArray initWithDataPointer` and pass
    outputs through `MLPredictionOptions.outputBackings` (no copies). fp16 inputs need fp16 constants (pad value, eps).
- **Compare variants on min GPU ms/step** (command-buffer timestamps) as well as best-of-n wall
  time; on a shared box wall time swung 2x between identical runs.
- **Implementation language**: if the user names a new or niche language, check that its compiler
  is actually released before planning around it; otherwise build in asm + small portable C and
  keep the glue thin so a later port is cheap.

### M5 matrix units (Metal 4 tensor ops)
- Use MetalPerformancePrimitives `matmul2d` for every GEMM with M >= ~32 rows (prefill, ViT): ~30 TFLOPS with half A, ~15 with fp32 A, on an M5 Max. simdgroup_matrix kernels are left far behind.
- Xcode's offline `metal` may predate Metal 4 (`-std=metal4.0` rejected) while the OS supports it. Embed the source (`xxd -i`) and compile at runtime with `languageVersion = 0x40000` (0x40001 for `metal_fp8_e4m3_format`).
- fp8 e4m3 weights can be wrapped directly as `tensor<device metal_fp8_e4m3_format,...>` over a `uchar*`. For NVFP4, dequantize 64x64 tiles into threadgroup half, then run matmul2d in `multiply_accumulate` mode into a cooperative tensor.
- Gotchas:
  - call members as `op.template get_destination_cooperative_tensor<...>()` inside templates;
  - use `is_valid_element`, not `get_mask`;
  - Metal has no `erf`, so write a polynomial;
  - bind `slice()` results to named variables before `run()`.
- Flash attention fits this model: run S = QK^T into a cooperative tensor, `store` it to threadgroup memory, do the online softmax with plain threads, then multiply_accumulate P·V into an O cooperative tensor and rescale rows through `get_multidimensional_index`. Sweep tile sizes, because 32q x 64k beat 64x64.
- Parity: a ViT with fp32 activations x bf16 weights reached rel L2 ~1e-5, while half activations gave 2.5e-4. Measure end-to-end before choosing half.
- Prefill MoE: group the rows by expert in one bucket/scan/scatter threadgroup, so each expert is read once per chunk. A chunk of ~2048 rows took prefill from ~130 to ~1040 tok/s.
- A 3-row union-expert kernel for spec verify saves little on real text, because different rows rarely share experts. Profile with real rows, not copies of one row.
- Add a greedy fallback when spec acceptance collapses: a verify step costs 1.4-1.8x a greedy step.
- Stale GPU lock files: check that the holder PID is alive before treating the lock as busy.
- Attribute background GPU load per process from IORegistry `AGXDeviceUserClient` AppUsage `accumulatedGPUTime` deltas (no sudo). Screen streaming (VTEncoderXPCService) and video playback can take 35-100% of the GPU and made prefill look 30% slower on image prompts than on text; per-layer GPU sums were in fact equal.
- Grouped MoE prefill: one threadgroup per (n-tile, expert) leaves a long tail on hot experts. Build a GPU worklist of (expert, 64-row block) and dispatch indirectly. It is bit-exact and gave +10-17%.
- Exact global ViT attention at ~13k patches is fp32-matmul bound (~2.7 s on M5 Max). Any single half operand (Q, K or P/V) costs ~1.2e-4 rel L2 at the tower output, and K/V mean-centering does not fix it. Check the model config for windowing before promising <1 s.
- matmul2d over a tail tile with tensor extents: verify against the reference at several tile sizes. KL that changes with tile size points to a masking or tail bug, not to precision.
- Background tool processes (non-foreground shells) can produce no output from Metal binaries. Run benchmarks in the foreground under a timeout.

## Weights and quantization

- Repack once into a page-aligned single file in the kernel's tile layout (scales co-located with
  weights, each MoE expert contiguous so it is one streaming read) with a manifest. Make the
  converter stream tensor-by-tensor and resumable; holding all tensors needs more RAM than the box.
  Verify tensor names and scale-group sizes against real shard headers (fetchable from HF without
  downloading weights) before converting.
- **Lower-precision requant is layer-depth sensitive**: whole-category requants (e.g. all Mamba
  projections FP8->NVFP4, lm_head) failed the gate and AWQ/scale fitting did not rescue them; a
  per-tensor single-swap KL sweep found early layers fragile and late layers nearly free. Requant
  only tensors whose individual swap costs tiny KL, then check the stack.
- Expert pruning does not cut bytes/token (only memory), and routing tends to be broad; skip it
  unless memory is the constraint.
- **MTP speculative decoding**: feed the MTP head the *final-normed* hidden state, embedding first
  in the concat; validate by acceptance rate (raw hidden state gave ~30%, normed ~95%). It only
  speeds decode once kernels verify k rows in one weight pass and SSM/conv state can roll back.
  Measure the verify rows' expert overlap (here 35%) and count the MTP head's own lm_head read to get
  the real spec roofline. MTP can chain: feed its own block output through its final_layernorm (not
  the main norm_f) to draft a 2nd token (92% conditional acceptance vs 23%); keep one SSM state buffer
  per acceptable prefix and advance an index instead of copying.
  Double-buffer SSM/conv state per layer so rollback is a pointer flip, and encode the next step
  assuming accept (re-encode on reject). Add an automatic fallback to plain greedy when acceptance
  collapses (repetitive or random-token input drops it to ~0 and spec becomes slower than greedy).
  k-row and 1-row paths round differently, so spec output diverges from greedy at near-ties: report
  it as "matches greedy except at near-ties", not lossless, unless made bit-exact.
- **Spec-decode roofline** is not the single-token one: bytes/step = shared weights + k x routed
  expert bytes (expert sets of the k rows rarely overlap), tokens/step ~= 1 + acceptance for one
  draft. Report effective tok/s against this, and note that >100% of the single-token roofline only
  means more than one token per weight pass. Measure expert overlap and MTP-head bytes rather than
  assuming them.

## Decode lessons (MoE + MTP)

- Shortlist the draft lm_head: build a quantized (e.g. NVFP4) copy, take the top-k per vocab block, then rescore the candidates exactly using the full head's per-lane arithmetic. Prove it is exact with a check mode that counts drafts differing from the full head. This cut the draft head by about 27% with 0 mismatches.
- Never change the fp32 reduction order (partial-group count, split-K) in a verify path. In one test a faster MoE_P setting made spec diverge from greedy within 10-30 tokens. Check spec-vs-greedy token parity on every change, not only the KL gate.
- On a shared box, bisect any token change against other agents' uncommitted working-tree code (env-toggle their new paths) before blaming your own.
- Use interleaved A/B (variant, base, variant, ...) for per-op timing. A single end-to-end run has +-1.5 ms/step noise even on an idle GPU.

## Running the work

- Parallel agents (baseline/bench, kernels, engine, weights) share one local repo with strict
  directory ownership, a CONTRACT.md (tensor shapes, packed layout, kernel ABI, bench CLI, gate)
  and NOTES-<role>.md; agents build on synthetic tensors with contract shapes until real ones land.
- Keep a BRIEF.md with goal, constraints and current state in the repo so a paused or relaunched
  wave restarts from a short prompt.
- Benchmarks on a shared box are noisy: concurrent MLX/Metal runs evict the model from page cache.
  Check nothing heavy is running, report best-of-3, add `.metadata_never_index` to model dirs.
- Run one downloader only: two `hf download` processes on the same repo fight over locks;
  `HF_XET_HIGH_PERFORMANCE=1` and it resumes.
- Every reported number comes from a command that was run, cited with it.
- When two agents share the GPU (speed work plus an eval), give them a lock file
  (`/tmp/<proj>-gpu.lock`) and tell both; speed numbers taken while the other holds the GPU are
  invalid.

## Is it functional, and how does it compare

- Speed and logit parity are not capability. Before claiming the engine "works" for a VLM/agent
  model, check vision-embedding parity on real images, score an open benchmark for the model's job
  (e.g. ScreenSpot click-in-bbox with the card's exact prompt format) against the reference and the
  vendor's published number, and run a sandboxed live suite (local HTML app + headless Playwright,
  never the real desktop). Compare to other agents only via cited published scores, not paid APIs.
- For a vendor-native comparison (accuracy and speed), run the model on the vendor stack on fleet
  hardware (e.g. vLLM/TensorRT-LLM NVFP4 on a DGX Spark). Check free memory first: a 75 GB model
  needs a nearly idle 128 GB Spark. 0% GPU utilization does not mean unused: identify each
  memory-holding service (cgroup -> unit name) and read its recent request log before stopping
  anything; production or teammate-facing servers need the user's explicit window. Also confirm
  the account can run the vendor container (docker group) before planning the run.
- For agent workloads, report screenshot-to-first-action latency (vision + prefill of 1-3k image
  tokens + a ~1k-token answer budget, since the model writes prose before coordinates), not just
  decode tok/s: vision and prefill dominate each step.
- Background GPU load on a Mac is often WindowServer plus VTEncoder/VTDecoderXPCService (screen
  recording/sharing); identify it before benchmarking and tell the user rather than killing it.
- Split parallel speed agents by pipeline stage (vision/prefill, decode/spec, ANE) with file
  ownership; when one agent reports another's uncommitted path fails the gate, steer the owner
  immediately so it does not commit a failing default. A GB10 has ~273 GB/s, below an M5 Max GPU's ~587 GB/s, so the
  Mac can win decode on bandwidth alone; accuracy parity is the real test.
- Describe provenance honestly: an engine written from the vendor's reference modeling code is an
  independent implementation, not clean-room. Before any public release, check the model/code
  license and that no reference code was copied verbatim.
