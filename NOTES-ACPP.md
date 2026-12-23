# NOTES-ACPP (X: actual-cpp comparison)

Question: does Actual Computer's llama.cpp fork (github.com/actual-computer/actual-cpp, MIT, commit 80766f5) make this
model faster on the M5 Max, or is it irrelevant next to our engine? Private aci-cpp has the same README and was not cloned.

Setup: built in ~/Repos/actual-cpp-bench (outside this repo), cmake `-DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release`.
Model: the exact checkpoint exists as a GGUF, `unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF` NVFP4 (77.7 GB, arch
nemotron_h_moe, 89 blocks incl. MTP, 512 experts top-22) + `mmproj-BF16.gguf` (RADIO tower) + LiLiCorr drafter. No proxy
needed. actual-cpp supports it natively: `src/models/nemotron-h-moe.cpp` (incl. MTP graph), `conversion/nemotron.py`
(NVFP4 checkpoint conversion), `tools/mtmd/models/nemotron-v2-vl.cpp`/`nemotron-omni.cpp`, Metal NVFP4 GEMV/GEMM kernels.
Scripts and raw output: `compare/actual-cpp/` (bench.sh, bytes_per_token.py, results/).

Conditions: GPU was NOT idle: ~31% background (WindowServer ~17%, Safari ~13%, per gpuwho.py) throughout; it never
dropped to ~0 during the window. Every run went through bench/gpulock.sh, and our engine was re-measured in the same
session, so the A/B is fair; absolute numbers for both are below idle (ours idle: greedy 49.8, spec ~73).

## Results (M5 Max, same session)

| metric | actual-cpp (NVFP4 GGUF) | our engine | command |
|---|---|---|---|
| decode B=1 greedy | 22.94 tok/s (llama-bench tg128, ±0.08) | 42.5-43.3 tok/s (idle 49.8) | bench.sh tg / bench/spec3.sh |
| weight bytes/token | 14.64 GB (Mamba in/out BF16, lm_head Q8_0) | 10.1 GB (Mamba FP8) | bytes_per_token.py, ROOFLINE.md |
| % of 587 GB/s | ~58% (343 GB/s incl. ~0.34 GB state; ceiling ~39 tok/s) | 86% idle | |
| MTP spec | 52.2 tok/s, code prompt, k=4, 83% accept; 34.3-34.9 on chat prose (k=2/3/4, 45-66%) | 63.7-73.8 (k=3), chat prompts | llama-speculative-simple --spec-type draft-mtp |
| LiLiCorr drafter | 38.8 tok/s (code prompt) | n/a | --spec-type draft-lilicorr |
| prefill 512 / 1k / 3k | 799 / 808 / 737 tok/s (ub 2048, fa on) | 1156-1164 (3353 tok, this session) | bench.sh pp / engine/m5 --bench |
| vision 1280x800 (1000 tok) | 586-589 ms (f16 K/V flash attn, bf16 weights) | 666 ms fp32, rel-L2 8.3e-6 | llama-mtmd-cli -v / visbench |
| screenshot -> 1st token | 0.59 + 2.02 s (1019 tok at 504 tok/s, default ub 512) | ~0.67 + ~0.9 s | |

Spark reference (their published `benches/nemotron/nemotron-dgx-spark.md`, a different model and quant:
ggml-org/Nemotron-3-Super-120B-GGUF Q4_K on GB10 CUDA): ~19.8 tok/s TG and ~767-774 tok/s PP at B=1. Not comparable
to either column above beyond order of magnitude.

Prompts differ between the two spec rows (we use eval/cand/metal3 p01-p07 ids; theirs is a raw string prompt), so
compare spec loosely. Their vision is faster partly because it runs half-precision attention; our notes (phase 6)
measured that path at ~1e-4 rel-L2, which fails our 1e-4 parity bound.

## Verdict

Not faster: on this model actual-cpp is ~0.53x our greedy decode, ~0.7x our prefill, ~0.75x our spec, and ~1.13x our
vision (at lower precision). Decode loses mostly on bytes (the GGUF widens the FP8 Mamba projections to BF16: +4.5
GB/token) and on bandwidth efficiency (58% vs 86%). Useful as: (1) an independent second implementation of the exact
checkpoint for cross-checking our outputs (incl. vision via mtmd); (2) a source of a few kernel ideas, below.

## Transferable ideas (MIT; attribute if code is ported)

1. Chunked SSD scan for prefill (`ggml-metal/kernels/ssm.metal: kernel_ssm_scan_ssd_mma_f32`): per chunk of tokens it
   computes C·B^T once with simdgroup 8x8 MMA and reuses it across head_dim tiles, instead of our per-token sequential
   `mamba_ssm_rows` loop. Measured ceiling (timing-only `NM5_SKIP_SSM`, skip_ssm_probe.patch): our scan costs ~0.6 s
   of 2.9 s per 3353 tokens; removing it gives 1160 -> 1467 tok/s (+26%). A chunked SSD kernel would plausibly recover
   most of that (+15-20% prefill, ~0.1-0.15 s off screenshot->action). fp32 MMA keeps parity in reach; gate it like
   the MoE worklist (KL vs current path). TOP ITEM; not prototyped here (a real kernel, not a cheap change).
2. Byte-exact rollback test methodology (`tests/test-rs-rollback-exact.cpp`): compare serialized SSM/conv/KV state
   bytes after partial-accept + replay against a batch-boundary-at-the-cut reference, with a no-rollback control to
   calibrate batch-composition noise. Cheap to port as a test for our triple-buffered SSM rollback; would turn
   "matches greedy except near-ties" into a measured statement. Gain: correctness, not speed.
3. Load-adaptive MTP draft length (`LLAMA_SPEC_DRAFT_ADAPT`, common/speculative.cpp): their tuned default is k=4 for
   this model. We already have greedy fallback; per-prompt k choice (k2 vs k3 swing above: 61-64 vs 64-74) is a
   small, measurable knob (+0-5% on prose).
4. Fused ADD + RMS_NORM (+MUL) (`norm.metal`): we measured small fusions at <1.5%; low priority.
5. Command-buffer failure recovery (`metal-reliability`: fail the next graph once and recover; cap reported free memory):
   robustness for `serve`, not speed.
Not transferable / no gain: their NVFP4 GEMV (dequant-then-dot, 2 rows/SG) is what we already beat; tensor-API Q4_K/Q8_0
GEMMs target other quants; f16 vision attention fails our parity; DFlash/LiLiCorr drafter was slower than MTP here.

Disk: models use ~220 GB; the GGUF download left ~28 GB free. Delete ~/Repos/actual-cpp-bench/gguf (79 GB) with
`trash` when the comparison is no longer needed.
