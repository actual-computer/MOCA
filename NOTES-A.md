# NOTES-A (status)

- CONTRACT.md v1 written from real config/headers (Mamba-2 x40, latent MoE x40, NoPE GQA attention x8,
  MTP 1 layer). Adopted D's LAYOUT.md with amendments (§3). Kernel ABI = C's gemm_fn (§4).
- Native Mac path: llama.cpp (nemotron_h_moe, PR #20411) and mlx-lm (nemotron_h with latent MoE) both
  support the Nemotron 3 Super *text* architecture, but neither loads this modelopt NVFP4 VL checkpoint
  (llama.cpp convert rejects quant_method modelopt). Community GGUF/MLX quants are of the separate
  Nemotron-3-Super BF16 release (different weights), so they are a speed reference only.
  Baseline chosen: MLX with THIS checkpoint loaded directly (ref/mlx_nemotron.py): NVFP4 experts native
  (mode nvfp4, bytes copied, per-expert global_scale = weight_scale_2*2688, verified bit-level by
  ref/nvfp4_mlx_probe.py), FP8 tensors dequantized to BF16 (exact) or q8 (MLX affine, ~same bytes).
- Golden: ref/np_ref.py independent numpy fp32 forward; eval/run.py golden/check; bench/run.sh.
- Bandwidth: CPU 265.8 GB/s (18 thr), GPU 587.3 GB/s -> roofline 26.3 / 58.0 tok/s (ROOFLINE.md).
- Download: parent's `hf download ... --max-workers 16` (pid 61207) is the one running; link is ~8-10
  MB/s total, so ~2 h for 75 GB. Do not start a second downloader: two processes fight over locks
  and duplicate .incomplete files.
