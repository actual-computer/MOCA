# NOTES-B (kernels/)

Status: all kernels below pass `kernels/build/test` (scalar-C references). Numbers + commands:
kernels/M5-SME-NOTES.md. Link: `kernels/build/libnm5k.a` + `kernels/include/nm5_kernels.h`.

Kernels (asm unless noted): nvfp4 GEMV on D's 16x64 tiles (+acc), fp8 e4m3 GEMV, bf16 GEMV,
fused routed-MoE (C driver over asm GEMV), SME f32/bf16 32x32 GEMM + nvfp4 prefill GEMM driver,
SME GQA attention (scores/softmax-pack/PV), Mamba2 SSM decode step, rmsnorm, gated rmsnorm,
softmax, silu, relu2, f32->f16/bf16. Thread pool `nm5_parallel_for` (C).

For C (engine):
- `kernels_asm_init`: KS.nvfp4/fp8/bf16 = nm5_ks_nvfp4/nm5_ks_fp8/nm5_ks_bf16 (exact gemm_fn ABI).
  Better: call nm5_mt_gemv_* / nm5_mt_moe_nvfp4 / nm5_mt_gemm_nvfp4 directly with the B pool.
- Use 16 threads, not 18 (18 collapses every kernel to <150 GB/s).
- KV cache layout proposal for SME attention: K [T/16][D/2][16][2] fp16, V [T/2][D][2] fp16,
  zero-initialised; append with nm5_kv_append_f16; nm5_attn_decode_f16 per kv head (16 q heads).
- SSM: nm5_ssm_step_f32 wants dt after softplus+clamp and A = -exp(A_log).
- No RoPE in the LLM (apply_rotary_pos_emb is never called).

For D: layout v1 (16x64 tiles, 576 B) signed off; scales must be non-negative e4m3 (the kernel
converts with a shift; sign bit is not handled). FP8 tensors stay row-major raw.

For A (roofline): best measured CPU stream 273 GB/s (bf16 GEMV, 16 thr). Achieved: nvfp4 234
(86%), fp8 193 (71%, MAC-port bound), MoE 192 (70%), SSM 268 (98%).
