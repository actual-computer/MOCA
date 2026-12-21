"""Per-depth agreement of MLX baseline vs numpy reference (hidden state after N blocks).
usage: NEMO_MODEL=<dir> ref/.venv/bin/python ref/layer_check.py --ids 1,2,3 --layers 1 2 3 [--fp32]"""
import argparse, os, sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_nemotron as M
import np_ref

ap = argparse.ArgumentParser()
ap.add_argument("--ids", required=True)
ap.add_argument("--layers", type=int, nargs="+", required=True)
ap.add_argument("--fp32", action="store_true")
a = ap.parse_args()
ids = [int(t) for t in a.ids.split(",")]
for n in a.layers:
    model = M.build("bf16", M.MODEL, n_layers=n)
    if a.fp32:
        model.set_dtype(mx.float32)
    h = model.backbone.embeddings(mx.array(ids)[None])
    for layer in model.backbone.layers:
        h = layer(h, mask="causal" if layer.block_type == "*" else None, cache=None)
    hm = np.array(h[0].astype(mx.float32))
    hn, _, routes = np_ref.forward(ids, n, verbose=False)
    rel = np.abs(hm - hn).max() / np.abs(hn).max()
    cos = (hm * hn).sum(-1) / np.linalg.norm(hm, axis=-1) / np.linalg.norm(hn, axis=-1)
    print(f"layers={n} ({model.args.hybrid_override_pattern[n-1]}): max rel diff {rel:.4g}, min cos {cos.min():.6f}")
