"""Reference LM for grounding parity: A's MLX baseline (ref/mlx_nemotron.py, this checkpoint loaded directly,
NVFP4 experts native, FP8 -> q8) with the same vision rows spliced in place of <image> tokens. Greedy.
Runs under ref/.venv (mlx + mlx_lm):

  ref/.venv/bin/python cua-eval/mlx_ref.py <jobs.json> <out.jsonl> [--fp8 q8|bf16]
jobs.json: [{"id":..., "ids":[...], "emb": "<path f32 [k,4096]>", "n_new": N}]  (written by ground.py mlx-jobs)
"""
import json, sys, time
from pathlib import Path

import numpy as np
import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ref"))
import mlx_nemotron as mn  # noqa: E402

IMG = 18


class Inject:
    """Wraps backbone.embeddings: rows for token id 18 come from the pending vision embedding."""
    def __init__(self, emb):
        self.emb, self.rows = emb, None

    def __call__(self, ids):
        e = self.emb(ids)
        if self.rows is not None and ids.shape[1] > 1:
            m = np.array(ids[0]) == IMG
            if m.sum():
                assert m.sum() == self.rows.shape[0], (int(m.sum()), self.rows.shape)
                idx = np.nonzero(m)[0]
                full = np.array(e[0].astype(mx.float32))
                full[idx] = self.rows
                e = mx.array(full)[None].astype(e.dtype)
            self.rows = None
        return e


def main():
    jobs = json.load(open(sys.argv[1])); outp = Path(sys.argv[2])
    fp8 = sys.argv[sys.argv.index("--fp8") + 1] if "--fp8" in sys.argv else "q8"
    done = {json.loads(l)["id"] for l in open(outp)} if outp.exists() else set()
    t0 = time.time(); model = mn.build(fp8=fp8); load_s = time.time() - t0
    inj = Inject(model.backbone.embeddings); model.backbone.embeddings = inj
    for j in jobs:
        if j["id"] in done: continue
        inj.rows = np.fromfile(j["emb"], np.float32).reshape(-1, 4096)
        t1 = time.time()
        out = []
        cache = model.make_cache()
        logits = model(mx.array(j["ids"])[None], cache=cache)[:, -1]
        for _ in range(j["n_new"]):
            t = int(mx.argmax(logits, axis=-1).item()); out.append(t)
            if t == 11: break
            logits = model(mx.array([[t]]), cache=cache)[:, -1]
        rec = dict(id=j["id"], out_ids=out, wall_s=time.time() - t1, fp8=fp8, load_s=load_s)
        with open(outp, "a") as f: f.write(json.dumps(rec) + "\n")
        print(j["id"], out[:12], f"{rec['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
