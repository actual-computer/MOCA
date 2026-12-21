"""Fetch safetensors headers of every shard via HTTP range requests (no full download)."""
import json, struct, urllib.request, os, concurrent.futures as cf
R = "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/resolve/main/"
D = os.path.join(os.path.dirname(__file__), "headers")
def rng(f, a, b):
    req = urllib.request.Request(R + f, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req, timeout=60).read()
def one(f):
    p = os.path.join(D, f + ".json")
    if os.path.exists(p): return f
    n = struct.unpack("<Q", rng(f, 0, 7))[0]
    h = json.loads(rng(f, 8, 8 + n - 1)); json.dump(h, open(p, "w")); return f
idx = json.loads(urllib.request.urlopen(R + "model.safetensors.index.json").read())
json.dump(idx, open(os.path.join(D, "index.json"), "w"))
files = sorted(set(idx["weight_map"].values()))
with cf.ThreadPoolExecutor(16) as ex:
    for f in ex.map(one, files): pass
print(len(files), "headers")
