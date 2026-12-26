# Qwen3.8-27B — GGUF kernel log

Read-only split v3 mappings; Q4_K_M contains Q6_K as well as Q4_K. Both text sets include a blk.64 next-token head; do not count it in greedy bandwidth. Use separate Q8_0 MTP for speculation.

M5 Max streaming baseline: bench/membw/gpubw.m 2 10 best 593.8 GB/s, mean 565.5. membw.c + membw_kernels.S 2 GiB, 3 iterations, 4/8/16 threads: NEON best 171.2/248.6/290.1, SME 166.4/242.0/281.0 GB/s. Use 587 GB/s for comparison with MOCA.

From engine/q38:
```
clang -O3 -Wall -fobjc-arc -framework Foundation -framework Metal bench.m gguf.c -o "$TMPDIR/qbench"
bash ../../bench/gpulock.sh "$TMPDIR/qbench" "$HOME/Library/Application Support/actual/models"/qwen3.8*00001*.gguf
```
Repeated layer-zero GEMVs (cache effects possible), best GPU timestamps of three after warmup. Q4 gate 32 lanes/block 449.4 GB/s -> 16 lanes/block 601.3; sampled scalar relative L2 4.89e-7. Q6 down 480.1. Initial Q8 gate/down 583.6/563.8. GPU utilization at start 8%, then 0%. Not end-to-end decode.
