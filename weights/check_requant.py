"""Check requantised tensors in a packed variant against the HF source (rel RMS weight error).
usage: uv run --python 3.13 --with numpy weights/check_requant.py models/nemotron-nvfp4 models/packed-d1/model.bin"""
import json, sys
import numpy as np
import convert as C

hf, out = sys.argv[1], sys.argv[2]
man = json.load(open(out + ".manifest.json"))
mm = np.memmap(out, np.uint8, "r")
H = C.load_headers(hf); S = C.Shards(hf)
req = [t for t in man["tensors"] if "requant" in t]
errs = []
for e in req:
    d = C.dequant(np.asarray(mm[e["offset"]:e["offset"] + e["nbytes"]]).tobytes(), e)
    raw = np.asarray(S.get(H, e["name"]))
    if e["requant"] == "f8_e4m3":
        w = C.e4m3_to_f32(raw) * np.float32(C.scalar(S.get(H, e["name"][:-7] + ".weight_scale")))
    else:
        w = C.bf16_to_f32(raw)
    r = float(np.sqrt(((d - w) ** 2).mean() / (w ** 2).mean())); errs.append(r)
    assert np.isfinite(d).all() and r < 0.12, (e["name"], r)
print(f"{len(req)} requantised tensors OK: rel RMS min {min(errs):.4f} max {max(errs):.4f}")
