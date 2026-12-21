# M5 Max SME2 / NEON findings (role B)

Every number below comes from a command run on this machine (Apple M5 Max, 128 GB), build
`make -C kernels`. Other agents were intermittently loading the CPU (load avg ~4), so treat
numbers as +-15%; repeat runs are listed where they differed.

## Machine facts
`sysctl hw.perflevel0 hw.perflevel1 hw.optional.arm`
- 18 cores: perflevel0 "Super" 6 cores (one cluster, 16 MiB L2), perflevel1 "Performance" 12 cores
  (2 clusters of 6, 8 MiB L2 each).
- FEAT_SME, SME2, SME2p1, SVL = 64 B (512-bit) (`./build/probe` prints SVL).
  F32F32, B16F32, F16F32, I8I32, I16I32, F64F64, F16F16, B16B16 outer products.
- NOT present: FEAT_FP8, FEAT_SME_F8F16/F8F32, FEAT_LUT, SME_LUTv2 -> no hardware FP8 math;
  fp8 must be converted in software. FEAT_FHM, BF16, EBF16, I8MM present.
- C code must not target SVE (only streaming SVE exists); assembly uses `-march=armv9-a+sme2`.

## Bandwidth (DRAM stream, `./build/probe bw`, `./build/bench gemv_bf16`)
| reader | 1 thr | 6 | 12 | 16 | 18 |
|---|---|---|---|---|---|
| NEON ldp loop (probe) | 76.7 | 207 | 216 | - | 258 GB/s |
| SME ld1 (probe) | 126.9 | 212 | 246 | - | 238 GB/s |
| bf16 GEMV (real kernel) | 37.6 | 150 | 234 | **273** | 57 (collapse) GB/s |

- Best measured CPU stream: **273 GB/s** (bf16 GEMV, 16 threads). This is the CPU roofline used below.
- One core in streaming mode reads 127 GB/s (vs 77 NEON): SME loads have more MLP per core.
- **18 threads collapses** every multi-threaded kernel (57-145 GB/s): with all cores busy any OS
  preemption stalls the barrier. Use 16 threads (`nm5_pool_init(16)`).

## SME unit sharing per cluster (`./build/smeshare fmopa N`, `pthread_cpu_number_np`)
```
threads=1  total 1135 GOP/s            cpus 12..17 (Super cluster)
threads=2  total 2099 (1050 each)      cpus 12..17
threads=3  total 2100 (700 each)       cpus 12..17
threads=6  total 2072 (345 each)       cpus 12..17
threads=8  total 2540                  spills to cpus 6..11 (a Performance cluster)
threads=12 total 2535
```
- One SME (ZA) unit per cluster, shared: 2 threads saturate it (~2.1 TFLOP/s fp32 fmopa on the
  Super cluster); more threads on the same cluster just time-share it (per-thread rate = total/n).
- The scheduler fills the Super cluster (cpus 12-17) first; the Performance clusters' SME adds only
  ~0.45 TFLOP/s here. => SME work: ~2 threads per cluster; give the remaining cores NEON work
  (dequant/packing, GEMV) concurrently.
- Earlier `./build/probe compute` run (less load): fmopa_f32 1 thr 1685, peak 2419 GOP/s @12;
  bfmopa 1249 / 2478; smopa_i8 2646 / 4560; ZA sdot vgx4 1312 / 3026; streaming-SVE sdot only
  89 / 325 (SSVE non-ZA vector ops are slow: avoid elementwise work in streaming mode);
  NEON sdot 199 per core, scales linearly to 3438 @18 (and 5476 in smeshare sdot 18).

## Decode kernels (`./build/bench <name>`, 64 distinct 4096x4096 matrices, DRAM resident)
| kernel | 1 thr | 8 | 12 | 16 | % of 273 GB/s |
|---|---|---|---|---|---|
| gemv_nvfp4 (D's 16x64 tiles, int8 sdot) | 33.5 | 176 | 206 | **234 GB/s** | 86% |
| gemv_fp8 e4m3 (fmlal) | 18.6 | 109 | 155 | **193 GB/s** | 71% |
| gemv_bf16 (bfmlalb/t) | 37.6 | 188 | 234 | **273 GB/s** | 100% |
| moe_nvfp4 fused, top-22 of 512, 1024x2688 | 32.3 | 157 | 185 | **192 GB/s** (355 us/layer) | 70% |
| ssm_step (Mamba2 state r+w, 40 layers) | 42.9 | 209 | 241 | **268 GB/s** (31 us/layer) | 98% |

- fp8 is MAC-port bound per core: fp8 uses 4 widening fmlal per 16 weights, bf16 2 bfmlal per
  16 B; both run at ~4.7 G widening-MAC instr/s per core (18.6*4/16 = 37.6*2/16). The
  e4m3->fp16 conversion is table-free: `sshr #1` (bytes), `shl #7`, `and 0xbf`, `zip1/zip2`
  gives exact fp16 bits of e4m3*2^-8 (subnormals included); the 2^8 is folded into the scale.
  (First version with shll/sshr/bic: 161 GB/s @16.)
- MoE: 3 pool phases per layer (all routed up-proj tiles -> relu2+q8 per expert -> every down
  tile accumulates all 22 experts in order via the GEMV `acc` flag, no reduction/atomics).
  Short 1.5 MB matrices + 3 barriers cost ~18% vs the long-matrix GEMV.

## Prefill GEMM on ZA (`./build/bench gemm_`, M=512 N=4096 K=4096, incl. packing/dequant)
| | 1 thr | 3 | 6 | 12 | 18 |
|---|---|---|---|---|---|
| f32 fmopa 32x32 | 708 | 1178 | 1054 | 1369 | 1905 GFLOP/s |
| bf16 bfmopa 32x32 | 1131 | 1568 | 1280 | 2044 | 2312 GFLOP/s |
| nvfp4 -> bf16 panel dequant + bfmopa | 975 | 1790 | 2147 | 2599 | **3057** GFLOP/s |
(second run of nvfp4: 1335 @6, 2223 @12, 2419 @18 -> noisy under other agents' load.)
- Single-thread bf16 reaches 1131/1249 = 91% of the bfmopa probe peak.
- nvfp4 beats bf16 because each thread dequantises one 32-column weight panel (K x 32 bf16, 256 KB,
  L2-resident) and reuses it for all M/32 row blocks; dequant (NEON-able scalar C) overlaps with
  other cores' SME use. e2m1*e4m3 is exact in bf16, gscale applied in fp32 after.

## Attention (SME) — `./build/bench attn`, one kv head x 16 query heads, D=128, 1 thread
| T | time | KV GB/s | GFLOP/s |
|---|---|---|---|
| 1024 | 21.9 us | 24.0 | 384 |
| 8192 | 95.1 us | 44.1 | 706 |
| 65536 | 778 us | 43.1 | 690 |
- QK^T: fmopa f16->f32 widening outer product, q pairs x K pairs; scores written with ZA
  *vertical* slices (St[T][16]) so the softmax is elementwise across 16 heads in NEON and packs P to
  fp16 pairs in the same pass. PV: 4 ZA tiles (16 rows x 64 d) per pass, 2 passes for D=128.
  The first version (horizontal stores + scalar C packing) ran 288 us at T=8192 (3x slower).
- Remaining cost at T=8192 is mostly the exp() of 131k scores (NEON poly) + 2 passes over V.

## Not needed / not done
- RoPE: Nemotron-H defines `apply_rotary_pos_emb` but never calls it in the LLM (attention has no
  positional encoding). No kernel.
- Prefill SSM: loop `nm5_ssm_step_f32` per token (state 4 MiB/layer stays in the 16 MiB L2);
  a chunked SSD scan on ZA is future work.
- Multi-threaded attention: callers can run the 2 kv heads (and T-splits) on different threads.

## Reproduce
```
make -C kernels && kernels/build/test            # 42 checks vs scalar C references, ALL PASS
kernels/build/probe [bw|compute]
kernels/build/smeshare fmopa 1|2|3|6|8|12        # per-cluster SME sharing
kernels/build/bench gemv_nvfp4|gemv_fp8|gemv_bf16|moe|ssm|gemm_f32|gemm_bf16|gemm_nvfp4|attn
```
