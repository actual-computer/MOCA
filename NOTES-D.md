# NOTES-D (weights/)

Status
- weights/convert.py v2: streaming + resumable; layout planned from real shard headers
  (weights/fetch_headers.py range-fetches all 88 headers). Manifest v2 in weights/LAYOUT.md;
  compatible with engine/model.c (names unchanged, fp8 `global_scale` emitted).
- Real-tensor round trip: `uv run --python 3.13 --with numpy weights/verify_remote.py 6` -> 6 random
  routed experts (layers 5..85) pack->unpack dequant-equal to direct HF dequant; scale group 16
  confirmed ([N, K/16] e4m3), no NaN scale codes. `convert.py verify` does the same on local shards.
- Full conversion waits on the download (link measured 55 Mbit/s, 756 ms RTT by `networkQuality`).
  Run: `uv run --python 3.13 --with numpy weights/convert.py convert models/nemotron-nvfp4 <out>/model.bin`
  repeatedly as shards land (idempotent).

Proposal for CONTRACT.md (A): manifest v2 as in LAYOUT.md; requant variants are separate .bin files
with the same names, `fmt` decides the kernel (B already has nvfp4 + fp8 GEMV).

Bytes/token levers (`uv run --python 3.13 weights/variants.py`, weights only):
  9.766 GB baseline | 7.848 mamba in/out FP8->NVFP4 (-19.6%) | 7.512 +latent BF16->FP8 (-23.1%)
  | 7.277 +lm_head NVFP4 (-25.5%) | 7.153 +attn NVFP4 (-26.8%) | top-k 16: 9.022 (-7.6%)
Weight-space error on real tensors (`weights/requant_error.py`; proxy, NOT accuracy):
  mamba L4 in_proj/out_proj FP8->NVFP4: rel RMS 0.093, cos(Wx) 0.9957
  latent fc1/fc2 + router gate BF16->FP8: rel RMS 0.027, cos 0.9996; latent BF16->NVFP4: 0.094
Accuracy deltas: pending A's eval + a running engine (nothing measured yet; no numbers claimed).
MTP: 1 MTP layer present; C's engine has MTP spec decode; acceptance rate needs the full model.
