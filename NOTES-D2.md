# NOTES-D2 (decode agent, final hillclimb)

All runs: M5 Max, packed model, chat prompts p01/p03/p05/p07, 128 tokens, `--eos -1`, under bench/gpulock.sh,
`bench/d2run.sh` (NM5_SYNC=1 prints commits/waits/GPU busy/GPU idle gap per step). The box was never idle this
session: WindowServer ~17% + VTDecoderXPCService ~13% (video playback) and other agents' jobs; gpubw read 518 GB/s
early and 489 GB/s at the end (587 on the idle day of phase 7). Ratios below are against same-session bandwidth.

## Results (best of 3, final binary adb1890, same session, GPU ~30% busy from other processes)
| | p01 | p03 | p05 | p07 | mean | spec ids == greedy |
|---|---|---|---|---|---|---|
| greedy (GPU ms/step) | 43.5 (22.97) | 43.4 (23.04) | 43.5 (22.99) | 42.8 (23.32) | 43.3 | - |
| greedy, old M=1 kernels (NM5_M1M=0) | 43.2 | 43.2 | 43.2 | 42.5 | 43.0 | - |
| MTP k=2 | 63.2 | 62.2 | 64.4 | 63.5 | 63.3 | 4/4 |
| MTP k=3 (default, adaptive) | 70.5 (37.4, acc 82) | 63.8 (36.5, 74) | 74.9 (37.6, 85) | 69.4 (38.8, 81) | 69.7 | 4/4 (before: 3/4, p01 differed) |
Earlier, quieter window (518 GB/s, d2tab): greedy 44.2-45.0, k3 fixed/adaptive mean 71.3/71.2, union MoE 70.5.
Greedy: 10.1 GB/token at 489 GB/s = 20.7 ms -> 23.0 ms measured = 90% of same-session roofline (88% at 518 GB/s).
Not at the 92% target. k=3 roofline (phase-4 estimate 15.0 GB/step, 2.73 tok/step) at 489 GB/s = 89 tok/s -> 78%.

## Findings
1. CPU sync is not the gap. 1.00 commit + 1.00 wait per greedy token, 1.02 per spec step (encode-ahead already
   pipelines). GPU idle between command buffers: greedy 0.0-0.7%, spec 0.9-2.3% (0.4-0.8 ms/step: the commit of the
   pre-encoded next step waits for the CPU accept decision). A GPU-resident ICB loop could recover at most that;
   not built. Committing the next step before the decision would waste a full ~37 ms step on every reject.
2. Expert packing: already contiguous per expert (up+down adjacent, 16 KiB aligned, weights/convert.py). T=1 routed
   MoE 5.43 ms for 2.73 GB = 97% of same-session bandwidth: no headroom from layout.
3. Multi-row verify MoE was 1.12-1.16x its bytes (not 1.6x; synthetic routing, NM5_PROFILE NM5_PC=27). New exact
   mode (default, NM5_MOE_EXACT=0 = old): union up (each expert read once), down per row in that row's slot order
   through the T=1 kernel. T=2 routed 12.2 -> 11.2 ms (no shared experts) / 10.2 -> 9.4 (8 shared, 1.06x bytes);
   T=3 18.3 -> 16.6 / 14.5 -> 13.2. End to end on chat prompts: within noise (k3 71.3 vs union 70.5 mean).
   Per-row (no union) is slower on real prompts (verify rows share many experts).
4. Spec == greedy now holds by construction: (a) exact MoE removes cross-row leakage; (b) NM5_M1M=1 (default) runs
   T=1 GEMVs through the M-row kernel templates (M=1), so verify rows and greedy steps do identical arithmetic.
   Same speed (layers T=1 20.84 vs 20.78 ms). Gate CONTRACT v1.1: top-1 98.86%, KL 0.00048, pass (d2m1m).
5. Exact-rollback test (engine/test/rbtest.sh, NM5_RBTEST=1): tier A replaces rows after the cut and requires kept
   Mamba conv+SSM state, KV rows and logits to be byte-identical; tier B requires the T=3 verify rows to equal T=1
   greedy replay. PASS on p01/03/05/07. Old union MoE: tier A fails (66.9 M SSM bytes differ at accept=0); old M=1
   kernels: tier B max |logit diff| 0.27.
6. Adaptive draft depth: NM5_Q3W/NM5_Q3 never switched on these prompts (k3 fixed 71.3 vs adaptive 71.2). k=2 63-65,
   k=3 69-71. k=4 (3 chained drafts) not implemented; acceptance of the 2nd chained draft is ~92% given the 1st, so
   a 3rd is plausible but the T=4 verify costs ~+8 ms (profile layers T=4 39 ms vs T=3 ~32).

## Not done / next
- Greedy gap (~2.3 ms/token over bytes): Mamba norm+conv+ssm+gn 1.05 ms, router 0.54, attention 0.76 are latency
  bound small ops; fusion across them is the remaining lever.
- k=4, and a measured k=3 roofline (real union bytes per step via NM5_OVL on the k=3 path).
Worktree: ../nemotron-m5-d2 (branch d2-work) was used so other agents' rebuilds don't swap the binary mid-bench;
models/, eval/cand, eval/golden, ref/.venv are symlinks to the main checkout.
