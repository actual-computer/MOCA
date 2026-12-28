# Qwen3.8-27B — GGUF kernel log

Read-only split v3 mappings; Q4_K_M contains Q6_K as well as Q4_K. Both text sets include a blk.64 next-token head; do not count it in greedy bandwidth. Use separate Q8_0 MTP for speculation.

M5 Max streaming baseline: bench/membw/gpubw.m 2 10 best 593.8 GB/s, mean 565.5. membw.c + membw_kernels.S 2 GiB, 3 iterations, 4/8/16 threads: NEON best 171.2/248.6/290.1, SME 166.4/242.0/281.0 GB/s. Use 587 GB/s for comparison with MOCA.

From engine/q38:
```
clang -O3 -Wall -fobjc-arc -framework Foundation -framework Metal bench.m gguf.c -o "$TMPDIR/qbench"
bash ../../bench/gpulock.sh "$TMPDIR/qbench" "$HOME/Library/Application Support/actual/models"/qwen3.8*00001*.gguf
```
Repeated layer-zero GEMVs (cache effects possible), best GPU timestamps of three after warmup. Q4 gate 32 lanes/block 449.4 GB/s -> 16 lanes/block 601.3; sampled scalar relative L2 4.89e-7. Q6 down 480.1. Initial Q8 gate/down 583.6/563.8. GPU utilization at start 8%, then 0%. Not end-to-end decode.

## M5 Max recheck · December 26, 2026

MOCA `bf10d41` vs actual-cpp checkout `80766f5`, same split GGUFs. Best of three per metric in the completed rerun, not a composite of different sessions. Rates in tok/s; RSS in MiB.

|Engine|Greedy 128|Text MTP off / on|1K warm / first touch|8K warm / first touch|Screenshot s|Screenshot peak RSS|Suite peak RSS|
|---|---:|---:|---:|---:|---:|---:|---:|
|MOCA Q4_K_M|21.549|21.257 / 26.259|560 / 370|500 / 469|4.924|142.91|169.62|
|actual-cpp Q4_K_M|22.872|—|616 / —|585 / —|6.162|34099.64|34099.64|
|MOCA Q8_0|19.733|19.442 / 27.083|680 / 330|565 / 513|5.179|142.89|169.59|
|actual-cpp Q8_0|14.914|—|606 / —|563 / —|7.370|45779.20|45779.20|

Method: `engine/q38/timing.py` workload under `bench/gpulock.sh`, Q8 first, wrapping each native command in `/usr/bin/time -l`. RSS is the largest reported child maximum, not Metal residency, total unified memory or evidence for a RAM floor. Actual-cpp uses `llama-bench -r 3` best samples, not separate cold or MTP tests. MOCA cold means first touch in a fresh process, not a disk-cache flush. Screenshot: launch to exit, `live_engine/task03_step0.png` (1280×800), same prompt and 32-token cap, different CLIs/templates; not a click accuracy test.

GPU screening: four 2-second `gpuwho.py` samples per check; required both device and summed listed clients below 10% on the last three before each trial and reference batch. A single stale first reading can explain 99 max / 9.9 mean over ten samples, not the interrupted Q8 trial’s 27.2 mean. WindowServer returned at 11–16% after the first new Q8 trial; no continuous idle guarantee. Q8 warm 8K is effectively tied with actual-cpp.

**Keep draft.** Q4 warm 8K trails in both sets (previously 562.603 vs 590.745). Earlier Q4 greedy reached 33.039 (90.8% of the 36.389 roof); the completed rerun reached only 59.2%. A separate check reproduced 32.88 but ended under sustained WindowServer and VTEncoder load (~24% and ~14%); final idle check timed out, excluded. Q8 reached 92.6% of 21.302. Neither quant reached 1,000 tok/s prefill. ScreenSpot-Pro remains 60/96 (62.5% vs 65.6% target). No new UI evaluation or MLX comparison.

## Hillclimb 2 (Dec 26), engine/q38/timing.py best of three under gpulock

External GPU load during these runs: WindowServer ~20% and openAndSavePanelService ~15% throughout, plus Drift.appex at times 33–66%. Measure again on an idle GPU before quoting any of this as final.

|engine|decode greedy (qrun 128)|text decode spec off / on|pp1024 warm / cold|pp8192 warm / cold|screenshot wall s|
|---|---:|---:|---:|---:|---:|
|MOCA Q4_K_M|31.86|30.00 / 31.78|614 / 395|508 / 474|4.81|
|actual-cpp Q4_K_M (llama-bench)|17.43|—|517|462|6.43|
|MOCA Q8_0|12.70*|12.58 / 16.49|450 / 273|418 / 386|6.45|
|actual-cpp Q8_0|12.95|—|541|493|8.18|

\*The Q8 greedy run was contaminated. A standalone run a few minutes earlier gave `qrun Q8_0 128` 19.08–19.19 wall (90% of the 21.30 ceiling), Q8 warm pp1024 1.548 s (662 tok/s), and pp8192 15.93 s (514 tok/s). Q4 standalone gave 31.96–32.0 tok/s, 87.9% of the 36.39 ceiling.

Steps, each gated: KL vs qref, rollback exact, gate.py.
1. Per-encoder GPU timestamp profiler (`Q38_PROF=1`, prof.inc).
   - 1k prefill before this step: 9.10 s, with FFN GEMMs dominating.
2. Half-activation MPP GEMM `gemm38`, dequantizing 64x64 Q4_K/Q6_K/Q8_0 tiles to threadgroup half.
   - pp1024: 9.10 → 2.65 s.
   - mmtest relL2 ≤ 2.1e-4.
   - Q6_K required byte loads; with uchar4 loads relL2 was 0.536.
3. Causal flash attention on the matrix units (`flashmpp38`, 32q x 64k).
   - pp8192: 25.31 → 15.52 s.
   - KL 1.2e-8.
4. Decode fusions.
   - Kernels:
     - addrms38 (residual + norm).
     - mgemv38, up to 4 projections from one input.
     - gateup38.
     - deltagate38 (conv + gates + norm).
     - split-K decode attention.
   - Wider Q4_K/Q6_K GEMV lanes: 8 lanes per block.
   - Q4 decode: 26.6 → 31.7 tok/s.
   - Per-family bandwidth: ffn_down Q6 457 → 553 GB/s; ffn_gate Q4 551 GB/s.
5. GPU-resident greedy loop: embedding and argmax on the GPU, one command buffer per token. Small wall gain.
6. Two-row verify GEMVs load each weight once (`q4dot8n`).
   - Spec was slower than greedy before this change (24.3 vs 28.95); after it, spec is faster (31.4 vs 27.8 tok/s on the bicycle prompt), with byte-identical output.
   - Spec is now on by default.
   - Projections that feed verification are compiled without fast math, because rollback was not exact under fast math. This cost nothing in speed (32.0 vs 31.85).
7. Prefill: one dispatch per input for q/k/v, for qkv/gate/alpha/beta and for gate/up. The column tiles of all weights are concatenated.
   - DeltaNet q/k is normalized once per row (`qknorm38`) instead of once per thread in the scan.
   - Logits are byte-identical to before.
   - Warm pp1024: 1.67 → 1.60 s GPU.
8. Weight pages are mapped at load on a side GPU queue (`touch38`, one read per 16 KiB page), so mapping overlaps tokenize, image decode and vision.
   - Screenshot wall, best of 3: 5.04–6.29 → 4.36–4.90 s.
   - Prefill inside the screenshot: 2.95–4.09 → 2.30–2.36 s.
9. Vision.
   - Built an FP32 numpy golden (vgold.py) following HF semantics. The old 0.0020 rel-L2 was measured against llama.cpp's ref, which is itself 2.09e-3 (FA) / 2.71e-3 (no FA) from FP32.
   - Float-activation MPP projections, matrix-unit attention and exact erf GELU in the merger now give rel-L2 4.27e-6 vs the FP32 golden.
   - Tower time: 2.27 → 0.514 s (1280x800, 40x25 grid).

Attempts that did not help, kept behind flags:
- Q4 multi-row GEMV (`Q38_Q4ROWS`): -8%.
- Interleaved gate/up (`Q38_GU_SEQ`): ±0.
- Half x for GEMV (`Q38_HALFX`): +0.2%.
- GEMV group 512: worse.
- Prefill 128x128 GEMM tile: slower.
- 256x64 GEMM tile: slower.
- Double-buffered B tiles: no gain.
- Flash attention with 128-key tiles: slower.
- CPU page-touch threads: slower than the GPU touch.

The last three prefill GEMM/attention attempts each gave < 2%. Decode is at about 88% of roofline (Q4) and 90% (Q8). Remaining decode time is in gateup38 (38%), qkv mgemv (16%) and ffn_down (23%), all already at 524–560 GB/s per family.

## M5 Max, best of three under gpulock (previous table, superseded)

Commands in HANDOFF.md. GPU at start 0–4%, gpuwho after 0%; throughput drifted even with no competing client. These are independent runs, not paired confidence intervals. Throughput in tokens/s. Screenshot is launch through 32 output tokens on a 1280x800 UI, not a verified successful click. Actual-cpp timings use llama-mtmd-cli with the same image and prompt, --temp 0 -n 32; its template may differ. MLX weights not present; no MLX measurement.

|engine|GPU decode|wall decode|wall / roof|pp1024|pp8192|screenshot wall s|
|---|---:|---:|---:|---:|---:|---:|
|MOCA Q4_K_M|16.496|16.262|44.7%|94.71|89.10|17.62|
|MOCA Q8_0|14.495|14.305|67.2%|116.49|111.94|15.95|
|actual-cpp Q4_K_M|—|21.417|—|512.78|558.37|6.09|
|actual-cpp Q8_0|—|13.776|—|769.11|539.55|7.08|

Traffic model at context 64: 15809082176 / 27233914176 active weight bytes, 313786368 recurrent read+write and 8519680 KV bytes. At 587 GB/s, greedy ceilings 36.389 / 21.302. Draft weights 1802201088 bytes; paired GEMV still invokes two dot products. No spec roofline claim. RSS reported by time on the Python wrapper does not measure GPU residency.

Q4 sweep (128 decode steps): caching tensor lookups improved 17.341 to 17.758 wall. Separating pair pipelines from greedy initially measured 16.453, then 24.926 in a cooler run (68.5% of roof); not a reliable gain. Final three group-size attempts vs 256: 128 gave 22.985 (-7.79%), 64 gave 21.961 (-11.90%), 32 gave 21.098 (-15.36%). Keep 256. Token IDs matched across variants. This is a dispatch-size plateau, not evidence of hardware saturation. The full table predates switching vision patch inputs to half and using tanh throughout; that reduced embedding error from 0.00209673 to 0.00199850, still failing.
