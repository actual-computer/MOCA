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

## Validation of the unchanged engine

- `gate.py`, nine prompts each against `qref`: 100% top-1, mean KL 2.01e-4 Q4 and 2.56e-7 Q8. Q4 `long.py` matched final top-1 at 8192 and 32768 tokens, KL 2.62e-7 and 1.83e-6.
- Q4 `rollback` matched history, state, KV and logits exactly on accept and reject. `vision-gold.sh` returned relative L2 4.27e-6 on the 1280×800 screenshot.
- A fresh local clone built Qwen and decoded a two-token prompt. `make test` with the existing tiny fixture passed ref/NEON and CLI; assembly remained outside tolerance, tokenizer smoke skipped and the Nemotron rollback script was absent.
- Archived UI results only: ScreenSpot-Pro text 39/48 vs icons 21/48. All 36 misses returned points and stopped normally; prioritize icon localization over truncation. ScreenSpot v2 remains a mixed-revision run. No new UI, MLX or Metal residency measurement.
