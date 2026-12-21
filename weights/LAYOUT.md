# Packed weight layout v2 (D) — `model.bin` + `model.bin.manifest.json`

Page = 16 KiB. Manifest: `{version:2, page, tile:[16,64], total_bytes, expert_spans, tensors:[...]}`;
each tensor: `name` (HF name, unchanged), `fmt`, `shape` (logical [N,K]), `offset`, `nbytes`,
optional `global_scale`, `input_scale` (HF activation scale, unused by weight-only kernels),
`expert:[prefix, idx]`, `requant:<src fmt>` (present only for re-encoded tensors).

Formats
- `nvfp4_t16x64` W[N,K]: 576 B tiles = 512 B fp4 nibbles (16 rows x 32 B, low nibble = even k) +
  64 B e4m3 scales ([16 rows][4 groups of 16]); tiles K-fastest within a 16-row block.
  y = sum(fp4 * e4m3) * global_scale (global_scale = HF `weight_scale_2`). Requires N%16, K%64.
- `f8_e4m3` W[N,K]: raw row-major bytes as in HF; `global_scale` = HF per-tensor `weight_scale`.
- `bf16`, `f32`, `i64`: raw.

Placement: tensors in natural name order; every routed expert's {down,up} contiguous (64 B aligned)
in one page-aligned span (`expert_spans["<prefix>.<e>"] = [offset, bytes]`); other tensors page-aligned.

Verified against the real checkpoint headers (all 88 shards, `weights/fetch_headers.py`):
43,079 output tensors, 20,992 expert spans (40 MoE layers + MTP, x512), 74.993 GB.
Routed expert up [2688,1024] / down [1024,2688] (latent 1024), group 16 along K, scale_2 scalar;
shared expert up [5376,4096] / down [4096,5376]; FP8: mamba in_proj [18560,4096], out_proj
[4096,8192], attn q/o [4096,4096], k/v [256,4096], lm_head [131072,4096]. All satisfy N%16, K%64.
MTP layer (attention + latent MoE, BF16 attention, NVFP4 experts) is present -> speculative decode.

Converter: streaming, offsets planned from headers, sparse preallocated file, pwrite per tensor,
resumable (`.done` sidecar), shards converted as they land. Peak RSS 0.31 GB measured
(`/usr/bin/time -l ... convert`). Requant experiments: `NM5_REQUANT="regex=nvfp4_t16x64;regex=f8_e4m3"`.
