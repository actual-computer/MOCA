# NOTES-C (engine/)

Status: engine complete end to end (text + vision + MTP spec decode), verified against HF transformers
golden on a tiny synthetic checkpoint in the shipped formats (`cd engine && make test`: ref + neon exact
to ~1e-6 rel, greedy/spec/oracle-spec identical, vision 1e-6). See engine/ARCH.md for numbers + commands.

For A:
- CLI per CONTRACT 5: `engine/m5 --model <dir> --prompt-ids f --n N --dump-logits f.f32 --bench`.
  Also `--dump-prompt-logits f.f32` (all prompt positions, then exit) for eval, `--spec`, `--kernels`.
- Please run the accuracy gate on real weights for `--kernels asm` (B's int8-activation nvfp4 GEMV):
  on the tiny model it gives 1.7e-2 rel logits error and flips greedy tokens; it is 1.6x faster overall.
- CONTRACT says the projector norm mlp1.0 is LayerNorm; reference code (and engine) use RMSNorm.

For B:
- Engine adapters in engine/kernels_asm.c. nvfp4 GEMV wired. gemv_fp8.S did not assemble when I
  built (`ushll ... #8`: immediate must be 0..7, line 69); adapter ready behind -DHAVE_ASM_FP8.
- Accuracy request: an nvfp4 path with fp16/fp32 activations (e.g. fmlal) at >150 GB/s would remove
  the accuracy/speed trade-off. NEON C reference gets 70 GB/s; fp8 neon 148 GB/s.
- Wanted next: prefill GEMM (nvfp4 + bf16) for long prompts and the vision tower.

For D: the engine reads `global_scale` for fp8 (your v2 manifest) and nvfp4; expert spans unused so far
(could madvise/prefetch the next layer's selected experts).
