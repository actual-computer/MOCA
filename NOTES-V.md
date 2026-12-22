# NOTES-V (cua-eval/: computer-use evaluation, role V) — done

Results and verdict are in cua-eval/README.md. In brief:
- Vision tower: matches the reference to rel L2 ~1e-5. ScreenSpot-v2: 90.2% (n=204). ScreenSpot-Pro: 37.5% (n=96),
  against NVIDIA's 42.25 for NVFP4. The MLX reference gives the same hit/miss on 24/24 items.
- Live sandbox: 7/10 tasks. Engine-native vision: 3/3 tasks.
- Engine gap: the C vision tower takes 4-15 min per screenshot on the CPU because it uses row GEMVs. It needs a GEMM
  on Metal or SME2.

## GPU lock (shared with phase-4)
- Protocol is phase-4's `bench/gpulock.sh`: the GPU is held while `/tmp/nm5-gpu.lock` exists. Acquire with an
  atomic noclobber / O_EXCL create of `<pid> <date> <who>`; release by deleting the file.
- V's `cua-eval/common.py:gpu_lock` follows the same protocol. It also removes stale locks whose pid is dead, and
  pauses 6 s after each release so a 5 s poller gets a turn.
- V held the lock per item or step, and once for the whole MLX parity run (~10 min).
- Before 23:05 on 12-21, V used flock on a persistent file, which blocked gpulock.sh waiters. That is fixed.
- V published no speed numbers measured while the GPU was shared.
- The MLX reference run loaded 72.8 GB and finished around 04:54 on 12-22. models/packed may have been evicted from
  the page cache at that point.

## Build (V never edits engine/ or metal/)
```
git archive HEAD engine metal kernels | tar -x -C cua-eval/build/snap
(cd cua-eval/build/snap/metal && make) && (cd cua-eval/build/snap/engine && make METAL=1 m5)
cd cua-eval/build/snap/engine
O="build/json.o build/ops.o build/model.o build/vision.o build/gen.o build/kernels_asm.o build/metal_fwd.o build/k/*.o"
F="-O2 -march=armv8.6-a+fp16+dotprod -I. -I../kernels/include -DHAVE_ASM_KERNELS -DHAVE_METAL"
L="-lm ../metal/build/libnm5metal.a -framework Metal -framework Foundation"
clang $F ../../../vis_dump.c $O -o ../../vis_dump $L
clang $F ../../../m5vl.c     $O -o ../../m5vl $L     # main.c + --emb <rows.f32>
```
Run m5vl with `NM5_BACKEND=metal NM5_METALLIB=cua-eval/build/snap/metal/build/nm5.metallib`.
Snapshot used for the results: HEAD d7652e0.

## Requests
- engine/C/E (vision): batch `vision.c`'s linear layers as a GEMM and its attention as blocked or SDPA, or move the
  tower to Metal. Torch MPS runs the same tower in 1.3 s at 1000 tokens; the engine takes 251 s.
- G/E (prefill): image prompts are 1-3.3k tokens, and prefill dominates each agent step. Speedups for long-prompt
  prefill matter more here than decode tok/s.
