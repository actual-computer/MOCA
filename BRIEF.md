# nemotron-m5 brief (shared by all agents)

Goal: run nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 (NVIDIA's open computer-use VLM,
120B total / 12B active MoE, 75.1 GB) natively on THIS Mac (Apple M5 Max, 128 GB unified memory,
FEAT_SME/SME2/SME2p1, 470 GB free disk) as fast as possible, near the memory-bandwidth roofline.
Hot loops in hand-written ARM64 assembly. First establish whether any native Mac path exists
already (MLX/mlx-vlm, llama.cpp/GGUF, NVIDIA's own) and use it as the baseline to beat.

Language: assembly (SME2/NEON) + C glue. Apple's GPU ISA is undocumented, so assembly = CPU. If
the CPU path cannot reach the bandwidth roofline, a Metal compute path is allowed and measured
honestly against it; report which is faster. The Blood language (anomalyco/blood, blood-lang.org)
was requested as an alternative but its compiler is unreleased (repo is README-only as of
2026-12-20); do not use it. Keep the C glue small and portable so a later Blood port is easy.

Decode is bandwidth bound: roofline tok/s = sustained bandwidth / bytes read per token. Report
achieved % of roofline for every engine.

Repo /Users/s2/Repos/nemotron-m5, local git, no remote, never push. Ownership:
A models/ ref/ bench/ eval/ ROOFLINE.md CONTRACT.md | B kernels/ | C engine/ | D weights/.
Write only your dirs, commit with role prefix, rebase carefully. Coordinate via CONTRACT.md
(A owns it; others propose in NOTES-<role>.md) and NOTES-<role>.md status. Build against
synthetic tensors with contract shapes until real ones exist.

THIS IS A RESUME. Existing state: D's converter (weights/convert.py, LAYOUT.md proposal: 16x64
tiles, 576 B with FP8 scales co-located, 16 KiB page-aligned experts; must be made streaming,
tensor-by-tensor, to fit 128 GB; tensor names/scale groups are assumptions to verify against the
real checkpoint). B's first kernels (NEON nvfp4 GEMV, SME2 GEMM microkernels, rmsnorm; B was mid-
fix: SME2 single-vector operands restricted to z0-z15). C had read the architecture, no code yet.
Model download had reached 108 MB; `hf download` resumes.

Rules: local compute only (no remote inference, no cloud GPU). Use `trash`, not rm. Never
fabricate a number: every reported number comes from a command you ran, cite the command.
uv + Python 3.13 for scripts. Plain-text final answer. Don't stop early: finish your role's
deliverables end to end, then report numbers vs baseline and roofline.

CURRENT STATE (phase 4, 2026-12-21): Metal engine (NM5_BACKEND=metal), models/packed, gate pass 98.98% / KL 0.0016.
Greedy 49.96 tok/s (86% of 58.1). MTP spec decode now drafts 2 tokens (chained MTP head, NM5_K=3 default): ~73 tok/s
GPU-time (best wall 76.6 on p05) vs ~69 with 1 draft. Measured k=2 spec roofline 89 tok/s (expert overlap 35%).
Zero-copy mmap wrap is at full bandwidth (no page/TLB penalty over 75 GB; superpages unsupported); the ANE shares DRAM
1:1 with the GPU (GPU alone 591 of rated 614 GB/s), so it cannot speed decode. Details: NOTES-G.md phase 4.
GPU coordination: wrap every model run/benchmark in bench/gpulock.sh (/tmp/nm5-gpu.lock).
