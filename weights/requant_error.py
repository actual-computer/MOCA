"""Weight-space error of re-encoding REAL checkpoint tensors at fewer bits (proxy only; accuracy
deltas come from A's eval). Reads tensors from local shards if present, else HTTP range fetch.
Usage: uv run --python 3.13 --with numpy weights/requant_error.py <name-regex> [max_tensors] [fmt]"""
import sys, re, os, struct, urllib.request, numpy as np
import convert as C
R = "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/resolve/main/"
HF = os.path.join(os.path.dirname(__file__), "..", "models", "nemotron-nvfp4")
H = C.load_headers(HF); S = C.Shards(HF)
def get(n):
    if S.ready(H[n]["shard"]): return np.asarray(S.get(H, n))
    h = H[n]; rq = urllib.request.Request(R + h["shard"], headers={"Range": "bytes=0-7"})
    b = 8 + struct.unpack("<Q", urllib.request.urlopen(rq).read())[0]
    rq = urllib.request.Request(R + h["shard"], headers={"Range": f"bytes={b+h['a']}-{b+h['b']-1}"})
    return np.frombuffer(urllib.request.urlopen(rq, timeout=600).read(), C.DT[h["dtype"]]).reshape(h["shape"])
rx, mx = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
fmt = sys.argv[3] if len(sys.argv) > 3 else "nvfp4_t16x64"
names = sorted([n for n in H if re.search(rx, n) and n.endswith(".weight") and H[n]["dtype"] in ("F8_E4M3", "BF16")], key=C.natkey)
names = sorted(names, key=lambda n: not S.ready(H[n]["shard"]))[:mx]
rng = np.random.default_rng(0)
for n in names:
    src = get(n)
    ref = C.e4m3_to_f32(src) * np.float32(float(get(n[:-7] + ".weight_scale").reshape(-1)[0])) if H[n]["dtype"] == "F8_E4M3" else C.bf16_to_f32(src)
    N, K = ref.shape
    q, g = (C.quant_nvfp4 if fmt == "nvfp4_t16x64" else C.quant_fp8)(lambda a, b: ref[a:b], N)
    got = C.dequant(np.ascontiguousarray(q).tobytes(), dict(fmt=fmt, shape=[N, K], global_scale=g))
    rel = np.sqrt(((got - ref) ** 2).mean() / (ref ** 2).mean())
    x = rng.standard_normal((K, 8)).astype(np.float32); y0 = ref @ x; y1 = got @ x
    yrel = np.sqrt(((y1 - y0) ** 2).mean() / (y0 ** 2).mean()); cos = (y0 * y1).sum() / np.sqrt((y0 ** 2).sum() * (y1 ** 2).sum())
    print(f"{n} [{N}x{K}] {H[n]['dtype']}->{fmt}: bytes {src.nbytes/1e6:.1f}->{q.nbytes/1e6:.1f} MB  weight_rel_rms={rel:.4f}  y_rel_rms(x~N)={yrel:.4f} cos={cos:.5f}", flush=True)
