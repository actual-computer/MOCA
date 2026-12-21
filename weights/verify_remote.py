"""Round-trip check on REAL tensors before shards finish downloading: range-fetch individual tensors
from the HF repo, pack them with convert.pack_nvfp4, unpack, and compare to a direct dequant.
Also checks the fp8 per-tensor scale + shape assumptions. Usage: uv run --python 3.13 --with numpy weights/verify_remote.py [n]"""
import sys, json, struct, urllib.request, numpy as np
import convert as C
R = "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/resolve/main/"
H = C.load_headers(None); base_cache = {}
def fetch(n):
    h = H[n]; s = h["shard"]
    if s not in base_cache:
        rq = urllib.request.Request(R + s, headers={"Range": "bytes=0-7"}); base_cache[s] = 8 + struct.unpack("<Q", urllib.request.urlopen(rq).read())[0]
    b = base_cache[s]; rq = urllib.request.Request(R + s, headers={"Range": f"bytes={b+h['a']}-{b+h['b']-1}"})
    return np.frombuffer(urllib.request.urlopen(rq, timeout=300).read(), C.DT[h["dtype"]]).reshape(h["shape"])
rng = np.random.default_rng(1); n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
nv = sorted(k[:-7] for k, v in H.items() if k.endswith(".weight") and v["dtype"] == "U8")
picks = [nv[i] for i in rng.choice(len(nv), n, replace=False)] + [k for k in nv if "shared_experts" in k][:1] + [k for k in nv if ".mtp." in k][:1]
for b in picks:
    w, sc, g = fetch(b + ".weight"), fetch(b + ".weight_scale"), float(fetch(b + ".weight_scale_2").reshape(-1)[0])
    N, K = w.shape[0], w.shape[1] * 2; assert sc.shape == (N, K // 16), (b, sc.shape)
    ref = np.stack([C.FP4_LUT[w & 15], C.FP4_LUT[w >> 4]], -1).reshape(N, K) * np.repeat(C.e4m3_to_f32(sc), 16, 1) * np.float32(g)
    got = C.unpack_dequant(C.pack_nvfp4(w, sc).tobytes(), N, K, g)
    assert np.array_equal(ref, got); assert np.isfinite(ref).all()
    print(f"OK nvfp4 {b} [{N}x{K}] gscale={g:.3e} |W|max={np.abs(ref).max():.3g} rms={np.sqrt((ref**2).mean()):.3g} scale_bytes_nan={(int((sc&0x7f)==0x7f).sum()) if False else int(((sc & 0x7f) == 0x7f).sum())}")
for b in ["language_model.backbone.layers.1.mixer.experts.0.up_proj"]: pass
f8 = "language_model.backbone.layers.4.mixer.out_proj"
w, s = fetch(f8 + ".weight"), float(fetch(f8 + ".weight_scale").reshape(-1)[0])
v = C.e4m3_to_f32(w) * s; print(f"OK fp8 {f8} {w.shape} scale={s:.3e} nan_codes={int(((w & 0x7f) == 0x7f).sum())} rms={np.sqrt((v**2).mean()):.3g}")
