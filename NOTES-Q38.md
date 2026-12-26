# Qwen3.8-27B — GGUF kernel log

Read-only split v3 mappings; Q4_K_M contains Q6_K as well as Q4_K. Both text sets include a blk.64 next-token head; do not count it in greedy bandwidth. Use separate Q8_0 MTP for speculation.

M5 Max streaming baseline: bench/membw/gpubw.m 2 10 best 593.8 GB/s, mean 565.5. membw.c + membw_kernels.S 2 GiB, 3 iterations, 4/8/16 threads: NEON best 171.2/248.6/290.1, SME 166.4/242.0/281.0 GB/s. Use 587 GB/s for comparison with MOCA.

From engine/q38:
```
clang -O3 -Wall -fobjc-arc -framework Foundation -framework Metal bench.m gguf.c -o "$TMPDIR/qbench"
bash ../../bench/gpulock.sh "$TMPDIR/qbench" "$HOME/Library/Application Support/actual/models"/qwen3.8*00001*.gguf
```
Repeated layer-zero GEMVs (cache effects possible), best GPU timestamps of three after warmup. Q4 gate 32 lanes/block 449.4 GB/s -> 16 lanes/block 601.3; sampled scalar relative L2 4.89e-7. Q6 down 480.1. Initial Q8 gate/down 583.6/563.8. GPU utilization at start 8%, then 0%. Not end-to-end decode.

## M5 Max, best of three under gpulock

Commands in HANDOFF.md. GPU at start 0–4%, gpuwho after 0%; throughput drifted even with no competing client. These are independent runs, not paired confidence intervals. Throughput in tokens/s. Screenshot is launch through 32 output tokens on a 1280x800 UI, not a verified successful click. Actual-cpp timings use llama-mtmd-cli with the same image and prompt, --temp 0 -n 32; its template may differ. MLX weights not present; no MLX measurement.

|engine|GPU decode|wall decode|wall / roof|pp1024|pp8192|screenshot wall s|
|---|---:|---:|---:|---:|---:|---:|
|MOCA Q4_K_M|16.496|16.262|44.7%|94.71|89.10|17.62|
|MOCA Q8_0|14.495|14.305|67.2%|116.49|111.94|15.95|
|actual-cpp Q4_K_M|—|21.417|—|512.78|558.37|6.09|
|actual-cpp Q8_0|—|13.776|—|769.11|539.55|7.08|

Traffic model at context 64: 15809082176 / 27233914176 active weight bytes, 313786368 recurrent read+write and 8519680 KV bytes. At 587 GB/s, greedy ceilings 36.389 / 21.302. Draft weights 1802201088 bytes; paired GEMV still invokes two dot products. No spec roofline claim. RSS reported by time on the Python wrapper does not measure GPU residency.

Q4 sweep (128 decode steps): caching tensor lookups improved 17.341 to 17.758 wall. Separating pair pipelines from greedy initially measured 16.453, then 24.926 in a cooler run (68.5% of roof); not a reliable gain. Final three group-size attempts vs 256: 128 gave 22.985 (-7.79%), 64 gave 21.961 (-11.90%), 32 gave 21.098 (-15.36%). Keep 256. Token IDs matched across variants. This is a dispatch-size plateau, not evidence of hardware saturation. The full table predates switching vision patch inputs to half and using tanh throughout; that reduced embedding error from 0.00209673 to 0.00199850, still failing.
