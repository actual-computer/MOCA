# Qwen screenshot resolution · December 28, 2026

Run `make qwen && make -C engine/q38 test-image`. Set `MOCA_QWEN_IMAGE_TOKENS=8192` for the higher cap. Evaluation used an external harness with Q4_K_M, BF16 projector, MTP, 128 output tokens, no thinking, and coordinates normalized to 0–1000.

Archive-assisted, not a fresh 300-image run. Matched IDs, dimensions, boxes and coordinate convention against the MOCA archives in HANDOFF. Reused unchanged grids (46 Pro, 202 v2); the historical v2 run spans two engine revisions. Replayed all potentially changed grids at 8192, with fresh 4096 controls only on both disputed icons and both v2 candidates.

- Pro: 60 → 64 / 96 (28 → 32 / 50 candidates). Gains: macos_common_macos_44, windows_common_windows_45, excel_macos_38, origin_windows_27. No observed losses. PowerPoint still missed.
- v2: 196 → 196 / 204, both candidates hit at both caps.
- Four fresh controls: median launch through answer 18.59 → 25.26 s, including memory instrumentation. macOS icon alone: 13.97 → 38.15 s, Metal allocation at vision buffers 22,872,522,752 → 23,462,608,896 bytes. Largest snapshot 23,558,373,376 bytes; not peak RSS. Single trials on a shared GPU, not isolated speed measurements.
- 1280×800 vision FP32 relative L2 4.268e-6; no large-grid FP32 comparison. Keep 4096 default.