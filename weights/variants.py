"""Bytes/token (weights only, batch 1, excl. vision/MTP/state) for requant/top-k variants, from real headers.
Usage: uv run --python 3.13 weights/variants.py"""
import json, glob, re, math, os
D = os.path.join(os.path.dirname(__file__), "headers"); B = {"F8_E4M3": 1, "U8": 1, "BF16": 2, "F32": 4, "I64": 8}
T = {k: v for p in glob.glob(D + "/model-*.json") for k, v in json.load(open(p)).items() if k != "__metadata__"}
def bpt(topk=22, mamba="fp8", latent="bf16", lmhead="fp8", attn="fp8", E=512):
    tot = 0
    for k, v in T.items():
        if not k.startswith("language_model.") or ".mtp." in k: continue
        n = math.prod(v["shape"]) * B[v["dtype"]]; el = math.prod(v["shape"])
        if k.endswith("embeddings.weight"): tot += v["shape"][1] * 2; continue
        if ".experts." in k and "shared" not in k: tot += n * topk / E; continue
        f = None
        if re.search(r"mixer\.(in|out)_proj\.weight$", k): f = mamba
        elif re.search(r"latent_proj\.weight$", k): f = latent
        elif "lm_head.weight" in k: f = lmhead
        elif re.search(r"[qkvo]_proj\.weight$", k): f = attn
        if f: tot += {"fp8": el, "bf16": 2 * el, "nvfp4": el * 0.5625}[f]; continue
        tot += n
    return tot / 1e9
V = [("baseline (checkpoint as shipped)", {}),
     ("mamba in/out FP8->NVFP4", dict(mamba="nvfp4")),
     ("+ latent proj BF16->FP8", dict(mamba="nvfp4", latent="fp8")),
     ("+ lm_head FP8->NVFP4", dict(mamba="nvfp4", latent="fp8", lmhead="nvfp4")),
     ("+ attn qkvo FP8->NVFP4", dict(mamba="nvfp4", latent="fp8", lmhead="nvfp4", attn="nvfp4")),
     ("baseline, top-k 16", dict(topk=16)), ("baseline, top-k 12", dict(topk=12)),
     ("all requant + top-k 16", dict(mamba="nvfp4", latent="fp8", lmhead="nvfp4", attn="nvfp4", topk=16))]
b0 = bpt()
for name, kw in V:
    b = bpt(**kw); print(f"{b:7.3f} GB/token  ({100*(b/b0-1):+6.1f}%)  CPU roofline {265.8/b:5.1f} tok/s  GPU {587.3/b:5.1f}  {name}")
