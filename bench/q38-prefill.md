# Q4 prefill experiment · December 27, 2026

**No kernel change retained.** On M5 Max, the GPU lock serialized our runs but did not isolate them. Video encoding alone reached 71% in a between-run sample. These diagnostics do not replace the December 26 benchmark.

With `Q38_PROF=1 Q38_WARM=1` on `bf10d41`, the gate/up GEMM accounted for 34.87% / 33.32% of encoder time at 1K / 8K, down projection 20.86% / 19.07%, and `scann38` 5.93% / 5.66%. Even a free recurrent scan implies only about 6% higher throughput on this profile, holding other times fixed. This is an analytical ceiling, not a skip run. Profiling includes the warmup and adds encoder boundaries.

Three rounds under `bench/gpulock.sh`, same split Q4_K_M files: warm `qrun` using the `timing.py` token pattern, reversing A/B order in round two, then actual-cpp `80766f5` (`llama-bench -ngl 999 -p 1024,8192 -n 0 -r 1 -o json`) each round. Best observed tok/s, **contaminated**:

|Prefill|Baseline|Packed Q4 unpack|actual-cpp|
|---|---:|---:|---:|
|1024|319.5|339.0|401.9|
|8192|296.0|304.1|366.6|

The candidate shifted and masked four packed bytes as one uint before widening, keeping the float scale and minimum. Final logits matched byte-for-byte in every pair, but it lost two of three 8K pairs. No decode or screenshot speed claim.

Separately, a four-row unroll of the serial DeltaNet recurrence (not a parallel triangular solve) matched all GPU outputs and final state byte-for-byte for 1, 7, 8, 255 and 256 rows with nonzero initial state and fixed gates. Sampled scalar FP32 maximum absolute error was 1.2e-7. At 256 rows the baseline/variant took 1.06/1.60 ms then 1.11/1.03 ms. No reproducible win.

## Eight-row parallel DeltaNet prototype (December 28)

Benchmark only. From `engine/q38` with toks built, run `make tri && bash ../../bench/gpulock.sh ./tri`. The first dispatch builds a triangular inverse per block/head by repeated squaring. The second solves eight updates across SIMD lanes and carries state between blocks. Missing rows use unit decay and zero beta.

Random nonzero state, variable gates, lengths 1/7/8/9/15/17/255/256: worst absolute differences from scann38 across all outputs/state were 1.12e-8/1.49e-7; sampled scalar FP32 (one column/head, outputs and state) 1.34e-7. Best of three GPU ms including factors at 256 rows: serial 0.5571 vs parallel 0.5136; at 9 rows 0.0780 vs 0.1117.

For real prompts use `Q38_WARM=1 bash ../../bench/gpulock.sh ./tri "$MODELS" Q4_K_M 1 serial.bin $ids`, then repeat with `Q38_TRI=1` and `tri.bin`; compare with `uv run --no-project --with numpy python kl.py serial.bin tri.bin`. Use timing.py's P(n) tokens. Warm serial/parallel wall seconds: 257 rows 0.4886/0.4878, 1024 rows 1.5279/1.5438, 1.5585/1.6085, 1.6727/1.6974 (serial first); 8192 rows 16.5515/15.6856 (parallel first, serial qrun). Final top-1 matched at each length; KL 4.47e-8, 1.65e-8, 2.84e-11 respectively. Lock entry and final device samples 0%. Order and drift confound speed: no consistent win or full gate, so qrun stays serial.

## Validation of the unchanged engine

- `gate.py`, nine prompts each against `qref`: 100% top-1, mean KL 2.01e-4 Q4 and 2.56e-7 Q8. Q4 `long.py` matched final top-1 at 8192 and 32768 tokens, KL 2.62e-7 and 1.83e-6.
- Q4 `rollback` matched history, state, KV and logits exactly on accept and reject. `vision-gold.sh` returned relative L2 4.27e-6 on the 1280×800 screenshot.
- A fresh local clone built Qwen and decoded a two-token prompt. `make test` with the existing tiny fixture passed ref/NEON and CLI; assembly remained outside tolerance, tokenizer smoke skipped and the Nemotron rollback script was absent.
- Archived UI results only: ScreenSpot-Pro text 39/48 vs icons 21/48. All 36 misses returned points and stopped normally; prioritize icon localization over truncation. ScreenSpot v2 remains a mixed-revision run. No new full UI or MLX run.

## Structural FFN experiments

The down variant fused SwiGLU with the half conversion and accumulated the down projection directly into the residual. The paired variant kept that residual epilogue but computed gate and up in two cooperative accumulators per tile, writing only the activated half result. Neither changed weight unpacking. Both matched the baseline final logits byte-for-byte for 257 rows and all three 1K/8K trials.

Same Q4 timing protocol above, rotating the order of the three MOCA variants each round before running the reference. **Discard for speed claims:** device utilization was 75% at lock entry and 58–66% at the final check. Best of three in tok/s:

|Rows|Baseline|Down|Paired|actual-cpp|
|---|---:|---:|---:|---:|
|1024|626.22|548.21|481.68|407.02|
|8192|388.84|357.64|275.75|360.64|

Paired lost all three 8K comparisons; down lost two. Neither prototype shipped.

## Mapping residency and Metal allocation

From `engine/q38`, run `Q38_MEMORY=1 bash ../../bench/gpulock.sh ./qrun "$MOCA_QWEN_DIR" Q4_K_M 1 /dev/null 9707 11` or substitute `Q8_0`. The optional snapshots are outside the prefill and decode timers. They still perturb wall time, so leave them off for throughput tests.

|Quant|Metal bytes after init|Metal bytes after one prefill row|Resident 16 KiB pages at both snapshots|
|---|---:|---:|---:|
|Q4_K_M|16,964,878,336|16,973,791,232|1,025,303 / 1,025,303|
|Q8_0|29,213,409,280|29,222,322,176|1,772,894 / 1,772,894|

`currentAllocatedSize` counts Metal allocations. `mincore` checks OS residency of the two mapped GGUF shards, not GPU page-table residency. Do not add the counters together. These warm-cache snapshots are neither peak usage nor minimum RAM requirements. The asynchronous touch may already have started at the first snapshot. In a separate Q8 gate run, residency rose from 1,691,128 to 1,772,894 pages after the first prefill. With reporting enabled, both nine-prompt text gates reproduced the KL and top-1 values above.

## Matched ScreenSpot-Pro audit

The archived MOCA and actual-cpp Qwen runs match on all 96 IDs, boxes, dimensions and coordinate conventions. On icons, both hit 21 and missed 25. Only actual-cpp hit the other two. All 21 icon items with equal prompt token counts agreed on hit/miss. Both disagreements had larger reference prompts (7,645 vs 4,114 and 5,121 vs 4,081 tokens). MOCA caps image input at 4,194,304 pixels. This suggests testing resize policy; the archives alone cannot isolate it from template or checkpoint differences. Text accounted for the remaining net one-hit gap (36 shared hits, four reference-only, three MOCA-only).

Replayed both disputed icons with `llama-mtmd-cli` on the same local Q4 and BF16 projector as MOCA, greedy, 128-token limit, the Qwen 0–1000 grounding prompt and an empty thinking block. With `--image-max-tokens 4096`, actual-cpp reproduced both archived MOCA misses exactly: `[690,459]` and `[54,10]`. Changing only the cap to 16384 recovered the macOS example (`[682,459]`) but not PowerPoint (`[975,8]`). This isolates a resolution-sensitive example, not a general accuracy gain. The higher cap is a limit, not a measured token count.
