"""Accuracy eval vs golden logits (CONTRACT.md §6).

usage:
  ref/.venv/bin/python eval/run.py make-prompts            # tokenize eval/prompts.txt -> eval/prompts/*.json
  ref/.venv/bin/python eval/run.py golden [--fp8 bf16]     # MLX baseline logits -> eval/golden/*.npz
  ref/.venv/bin/python eval/run.py check --cand DIR        # DIR/<name>.f32 = [T, V] float32 logits for the
                                                           # golden ids (engine: --dump-logits); prints gate
Gate (CONTRACT v1.1): top-1 agreement >= 98%, mean KL(golden||cand) <= 0.005 nats.
"""
import argparse, glob, json, os, subprocess, sys

import numpy as np

TOP1_MIN, KL_MAX = 0.98, 0.005   # CONTRACT §6 v1.1
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def compare(g, c):
    lg, lc = logsoftmax(g), logsoftmax(c)
    kl = (np.exp(lg) * (lg - lc)).sum(-1)
    return {"positions": len(g), "top1_agree": float((g.argmax(-1) == c.argmax(-1)).mean()),
            "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
            "max_abs_logit_diff": float(np.abs(g.astype(np.float32) - c).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make-prompts", "golden", "check"])
    ap.add_argument("--fp8", default="bf16")
    ap.add_argument("--cand")
    ap.add_argument("--gen", type=int, default=32)
    a = ap.parse_args()
    py = os.path.join(ROOT, "ref/.venv/bin/python")
    if a.cmd == "make-prompts":
        sys.path.insert(0, os.path.join(ROOT, "ref"))
        from mlx_nemotron import tokenizer
        tok = tokenizer()
        os.makedirs(os.path.join(HERE, "prompts"), exist_ok=True)
        blocks = open(os.path.join(HERE, "prompts.txt")).read().split("\n---\n")
        for i, p in enumerate(b.strip() for b in blocks if b.strip()):
            ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                        tokenize=True, return_dict=False)
            json.dump(list(map(int, ids)), open(os.path.join(HERE, f"prompts/p{i:02d}.json"), "w"))
            print(f"p{i:02d}: {len(ids)} tokens")
    elif a.cmd == "golden":
        os.makedirs(os.path.join(HERE, "golden"), exist_ok=True)
        subprocess.run([py, os.path.join(ROOT, "ref/mlx_nemotron.py"), "golden", "--fp8", a.fp8,
                        "--ids-file", os.path.join(HERE, "prompts"), "--out", os.path.join(HERE, "golden"),
                        "--gen", str(a.gen)], check=True)
    else:
        rows = []
        for f in sorted(glob.glob(os.path.join(HERE, "golden/*.npz"))):
            name = os.path.basename(f)[:-4]
            g = np.load(f)["logits"].astype(np.float32)
            cf = os.path.join(a.cand, name + ".f32")
            if not os.path.exists(cf):
                print(f"{name}: missing {cf}"); continue
            c = np.fromfile(cf, np.float32).reshape(-1, g.shape[1])[: len(g)]
            r = compare(g[: len(c)], c); r["name"] = name; rows.append(r)
            print(json.dumps(r))
        if rows:
            agg = {"top1_agree": float(np.mean([r["top1_agree"] for r in rows])),
                   "kl_mean": float(np.mean([r["kl_mean"] for r in rows]))}
            agg["pass"] = agg["top1_agree"] >= TOP1_MIN and agg["kl_mean"] <= KL_MAX
            print(json.dumps({"aggregate": agg}))


if __name__ == "__main__":
    main()
