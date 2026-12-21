# Packed weight layout (D proposal, v1 — needs B sign-off)

File `model.bin` + `model.bin.manifest.json`. Page = 16 KiB.

NVFP4 linear W[N,K] (fmt `nvfp4_t16x64`):
- Tile = 16 rows x 64 K = 576 B: 512 B fp4 nibbles (row-major, 32 B/row, low nibble = even k) then 64 B e4m3 scales ([16 rows][4 groups of 16]).
- Tiles ordered K-fastest within a row-tile: one 16-row output block is one contiguous stream (N/16 independent streams for multi-core split).
- Per-tensor fp32 `global_scale` in manifest. y = sum(fp4 * e4m3_scale) * global_scale.

Placement: each expert's tensors are contiguous (64 B aligned inside), expert span page-aligned
(`expert_spans` in manifest: offset, bytes) => one expert = one madvise/streaming read.
Non-expert tensors page-aligned. Other dtypes stored raw.

Verified: `uv run --python 3.13 --with numpy weights/convert.py --selftest` (bit-exact dequant round trip).
