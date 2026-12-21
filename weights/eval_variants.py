"""Accuracy of bytes/token variants on the real model (CONTRACT §6 gate), using A's MLX reference.

Requantization uses the converter's own numerics (weights/convert.py enc_e4m3/enc_fp4), so the MLX model
sees exactly the values the converter emits. Activations fp32 (like the golden), so only weight error shows.

usage: ref/.venv/bin/python weights/eval_variants.py VARIANT [VARIANT ...]   (one model build for all)
  VARIANT = '+'-joined parts: base mamba mamba_in mamba_out latent lmhead attn topk16 topk12 ...
            suffix ':fit' on a part = MSE-fitted NVFP4 scales (e.g. mamba:fit)
Appends a JSON line per variant to weights/results/variants.jsonl.
"""
import glob, json, os, sys, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "ref"), os.path.join(ROOT, "weights"), os.path.join(ROOT, "eval")]
import mlx_nemotron as M
from convert import enc_e4m3, enc_fp4, e4m3_to_f32, E4M3_VALS
from run import compare

FP4_LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
E4 = e4m3_to_f32(np.arange(256, dtype=np.uint8)).astype(np.float32)


def nvfp4_quant(w, fit=False, rows=2048):
    """f32 [N,K] -> (packed u8 [N,K/2], e4m3 scales u8 [N,K/16], global g). Same recipe as convert.quant_nvfp4.
    fit=True: per 16-group pick the e4m3 scale code (nominal-3..+1) minimising squared error, and the global g
    from a small grid, i.e. MSE-optimal clipping instead of max-abs."""
    N, K = w.shape
    amax = float(np.abs(w).max())
    gs = [amax / 2688.0] if not fit else [amax / 2688.0 * f for f in (1.0, 0.75, 0.5)]
    best = None
    for g in gs:
        P, S, err = [], [], 0.0
        for r in range(0, N, rows):
            wg = w[r:r + rows].reshape(-1, K // 16, 16)
            c0 = enc_e4m3(np.abs(wg).max(-1) / 6.0 / g).astype(np.int32)
            cands = [c0] if not fit else [np.clip(c0 + d, 0, 126) for d in (-3, -2, -1, 0, 1)]
            bq, be, bc = None, None, None
            for c in cands:
                sf = E4[c][..., None] * np.float32(g)
                q = enc_fp4(np.where(sf > 0, wg / np.where(sf > 0, sf, 1), 0))
                e = ((FP4_LUT[q] * sf - wg) ** 2).sum(-1)
                if bq is None:
                    bq, be, bc = q, e, c
                else:
                    m = e < be
                    bq = np.where(m[..., None], q, bq); be = np.where(m, e, be); bc = np.where(m, c, bc)
            err += float(be.sum())
            q = bq.reshape(-1, K)
            P.append((q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)); S.append(bc.astype(np.uint8))
        if best is None or err < best[3]:
            best = (np.concatenate(P), np.concatenate(S), g, err)
    return best[:3]


def to_nvfp4_linear(w, fit=False):
    p, s, g = nvfp4_quant(w, fit)
    return M.NVFP4Linear(mx.array(p).view(mx.uint32), mx.array(s), mx.array(np.float32(g * M.FP4_GS)))


class ScaledIn(nn.Module):
    """y = lin(x * inv_s). inv_s is folded into the preceding RMSNorm weight by the converter (exact)."""
    def __init__(self, lin, inv_s):
        super().__init__()
        self.lin, self.inv_s = lin, inv_s

    def __call__(self, x):
        return self.lin(x * self.inv_s)


def awq_linear(w, X, fit=False, alphas=(0.0, 0.25, 0.4, 0.5, 0.6, 0.75)):
    """Activation-aware NVFP4: per-input-channel s = mean|x|^alpha, quantise W*diag(s), pick alpha minimising
    ||X W^T - X diag(1/s) Q^T|| on calibration activations X [T,K]."""
    a = np.abs(X).mean(0) + 1e-6
    ref = X @ w.T
    best = None
    for al in alphas:
        s = (a ** al); s = s / np.sqrt(s.max() * s.min())
        p, sc, g = nvfp4_quant(w * s[None], fit)
        q = np.stack([p & 15, p >> 4], -1).reshape(w.shape)
        wq = FP4_LUT[q] * np.repeat(E4[sc], 16, 1) * np.float32(g) / s[None]
        err = float(((X @ wq.T - ref) ** 2).mean())
        if best is None or err < best[0]:
            best = (err, al, p, sc, g, s)
    err, al, p, sc, g, s = best
    lin = M.NVFP4Linear(mx.array(p).view(mx.uint32), mx.array(sc), mx.array(np.float32(g * M.FP4_GS)))
    m = ScaledIn(lin, mx.array((1.0 / s).astype(np.float32)))
    m.alpha = al
    return m


CALIB = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain how TCP congestion control works, with an example.",
    "def quicksort(a):\n    # complete this function and explain its complexity",
    "You are a computer-use agent. The screen shows a Chrome window with a search box and the Google logo. Task: search for the weather in Paris. Output actions as JSON.",
    "List five differences between mitochondria and chloroplasts.",
    "Résumez en français: The committee postponed the vote until next week due to missing documents.",
    "Solve: a rectangle has perimeter 30 and area 56. Find its sides.",
    "You are a computer-use agent. Screen: Settings > Display, slider 'Brightness' at 40%, toggle 'Night Shift' off. Task: turn on Night Shift and set brightness to 70%.",
]


def calibrate(model, max_tok=512):
    """Capture inputs of every Mamba in/out projection on CALIB prompts (disjoint from eval prompts)."""
    tok = M.tokenizer()
    store = {}

    class Rec(nn.Module):
        def __init__(self, inner, key):
            super().__init__(); self.inner, self.key = inner, key

        def __call__(self, x):
            store.setdefault(self.key, []).append(np.array(x.reshape(-1, x.shape[-1]).astype(mx.float32)))
            return self.inner(x)
    saved = []
    names = {"M": ("in_proj", "out_proj"), "*": ("q_proj", "k_proj", "v_proj", "o_proj"), "E": ("fc1_latent_proj", "fc2_latent_proj")}
    for L, b in enumerate(model.backbone.layers):
        for n in names[b.block_type]:
            saved.append((b.mixer, n, getattr(b.mixer, n))); setattr(b.mixer, n, Rec(getattr(b.mixer, n), (L, n)))
    saved.append((model, "lm_head", model.lm_head)); model.lm_head = Rec(model.lm_head, "lm")
    for p in CALIB:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True, return_dict=False)
        M.decode(model, ids, 64)
    for obj, n, v in saved:
        setattr(obj, n, v)
    X = {}
    rng = np.random.default_rng(0)
    for k, v in store.items():
        a = np.concatenate(v); X[k] = a[rng.choice(len(a), min(max_tok, len(a)), replace=False)]
    print(f"calibration: {len(X)} projections, {len(a)} tokens each", file=sys.stderr)
    return X


def to_fp8_linear(w, rowwise=False):
    """per-tensor (converter today) or per-output-row f32 scale (rowwise; scale vector applied after the GEMV)."""
    g = (np.abs(w).max(1) / 448.0)[:, None] if rowwise else np.float32(np.abs(w).max() / 448.0)
    q = enc_e4m3(w / g)
    return M.FP8Linear(mx.from_fp8(mx.array(q), dtype=mx.float32), mx.array(np.ravel(g).astype(np.float32)))


def wnp(mod):
    """dequantised f32 numpy weight of an FP8Linear / nn.Linear."""
    w = np.array(mod.weight.astype(mx.float32))
    return w * float(mod.scale) if isinstance(mod, M.FP8Linear) else w


class Swapper:
    def __init__(self, model):
        self.model, self.orig, self.cache, self.calib = model, [], {}, None
        self.blocks = model.backbone.layers

    def set(self, obj, name, key, make):
        if key not in self.cache:
            self.cache[key] = make(); mx.eval(self.cache[key].parameters())
        self.orig.append((obj, name, getattr(obj, name)))
        setattr(obj, name, self.cache[key])

    def apply(self, part):
        kind, _, opt = part.partition(":")
        fit = opt == "fit"
        if kind.startswith("topk"):
            k = int(kind[4:])
            for b in self.blocks:
                if b.block_type == "E":
                    self.orig.append((b.mixer.gate, "top_k", b.mixer.gate.top_k)); b.mixer.gate.top_k = k
            return
        targets = {"mamba": ("M", ["in_proj", "out_proj"]), "mamba_in": ("M", ["in_proj"]),
                   "mamba_out": ("M", ["out_proj"]), "attn": ("*", ["q_proj", "k_proj", "v_proj", "o_proj"]),
                   "latent": ("E", ["fc1_latent_proj", "fc2_latent_proj"]),
                   "latent4": ("E", ["fc1_latent_proj", "fc2_latent_proj"])}
        awq = "awq" in opt
        fit = "fit" in opt
        if awq and self.calib is None:
            self.calib = calibrate(self.model)
        if kind == "lmhead":
            w = lambda: wnp(self.model.lm_head)
            self.set(self.model, "lm_head", ("lm", opt), (lambda: awq_linear(w(), self.calib["lm"], fit)) if awq
                     else (lambda: to_nvfp4_linear(w(), fit)))
            return
        bt, names = targets[kind]
        for L, b in enumerate(self.blocks):
            if b.block_type != bt:
                continue
            for n in names:
                m = getattr(b.mixer, n)
                if kind == "latent":
                    mk = lambda m=m: to_fp8_linear(wnp(m), rowwise="row" in opt)
                elif awq:
                    mk = lambda m=m, L=L, n=n: awq_linear(wnp(m), self.calib[(L, n)], fit)
                else:
                    mk = lambda m=m: to_nvfp4_linear(wnp(m), fit)
                self.set(b.mixer, n, (kind, L, n, opt), mk)
        if awq:
            print("awq alphas:", [getattr(self.cache[(kind, L, n, opt)], "alpha", None) for L, b in enumerate(self.blocks)
                                  if b.block_type == bt for n in names], file=sys.stderr)

    def restore(self):
        for obj, name, v in reversed(self.orig):
            setattr(obj, name, v)
        self.orig = []


def evaluate(model):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "eval/golden/p*.npz"))):
        z = np.load(f)
        logits, _ = M.forward_all(model, [int(v) for v in z["ids"]])
        rows.append(compare(z["logits"].astype(np.float32), logits))
    return {"top1": float(np.mean([r["top1_agree"] for r in rows])), "kl": float(np.mean([r["kl_mean"] for r in rows])),
            "kl_max": float(max(r["kl_max"] for r in rows)), "positions": int(sum(r["positions"] for r in rows))}


def sweep(model, sw, kinds, budget, out):
    """Per-unit sensitivity: swap ONE tensor (layer L, proj n) at a time, measure KL/top-1; then greedily stack
    units by KL-per-GB-saved until the predicted KL reaches `budget`, and evaluate the stacked set."""
    SAVE = {"mamba_in": 18560 * 4096 * (1 - 0.5625), "mamba_out": 4096 * 8192 * (1 - 0.5625),
            "latent": 1024 * 4096 * 1.0}  # bytes saved per token per unit
    units = []
    for kind in kinds:
        bt, names = {"mamba_in": ("M", ["in_proj"]), "mamba_out": ("M", ["out_proj"]),
                     "latent": ("E", ["fc1_latent_proj", "fc2_latent_proj"])}[kind]
        for L, b in enumerate(sw.blocks):
            if b.block_type == bt:
                for n in names:
                    units.append((kind, L, n))
    res = []
    for kind, L, n in units:
        b = sw.blocks[L]; m = getattr(b.mixer, n)
        mk = (lambda m=m: to_fp8_linear(wnp(m))) if kind == "latent" else (lambda m=m: to_nvfp4_linear(wnp(m)))
        sw.set(b.mixer, n, (kind, L, n, ""), mk)
        r = evaluate(model); sw.restore()
        r.update(kind=kind, L=L, n=n, saved_gb=SAVE[kind] / 1e9)
        res.append(r); print(json.dumps(r), flush=True)
        with open(out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
    return res


def stack(model, sw, units):
    for kind, L, n in units:
        b = sw.blocks[L]; m = getattr(b.mixer, n)
        mk = (lambda m=m: to_fp8_linear(wnp(m))) if kind == "latent" else (lambda m=m: to_nvfp4_linear(wnp(m)))
        sw.set(b.mixer, n, (kind, L, n, ""), mk)
    r = evaluate(model)
    sw.restore()
    return r


def bench_mlx(units, n=128, plen=128, reps=3):
    """Decode tok/s in MLX (bf16 activations, GPU): baseline mlx-q8 vs the same model with `units` swapped
    (mamba units -> native nvfp4, latent units -> 8-bit, i.e. FP8 bytes), same process, interleaved reps."""
    mx.set_wired_limit(int(110e9))
    model = M.build("bf16")
    blocks = model.backbone.layers
    new = {}
    for kind, L, nme in units:
        m = getattr(blocks[L].mixer, nme)
        if kind == "latent":
            f = M.FP8Linear(m.weight, mx.array(1.0, mx.float32)); f.to_q8()  # 8-bit bytes like FP8 (8.5 bpw)
            new[(L, nme)] = f
        else:
            new[(L, nme)] = to_nvfp4_linear(wnp(m))
        mx.eval(new[(L, nme)].parameters())
    for _, mod in model.named_modules():
        if isinstance(mod, M.FP8Linear):
            mod.to_q8()
    mx.eval(model.parameters())
    old = {(L, nme): getattr(blocks[L].mixer, nme) for _, L, nme in units}
    ids = [int(v) for v in np.random.default_rng(0).integers(1000, 100000, plen)]

    def run():
        cache = model.make_cache()
        l = model(mx.array(ids)[None], cache=cache); t = mx.argmax(l[:, -1], -1); mx.eval(t)
        t0 = time.perf_counter()
        for _ in range(n):
            l = model(t[:, None], cache=cache)[:, -1]; t = mx.argmax(l, -1); mx.eval(t)
        return n / (time.perf_counter() - t0)
    out = {"base": [], "variant": []}
    for _ in range(reps):
        for which in ("base", "variant"):
            for (L, nme), v in (new if which == "variant" else old).items():
                setattr(blocks[L].mixer, nme, v)
            run() if not out[which] else None  # warm once per configuration
            out[which].append(run())
    r = {"engine": "mlx-q8 vs mlx-q8+d1", "gen_tokens": n, "prompt_tokens": plen,
         "base_tok_s": out["base"], "variant_tok_s": out["variant"],
         "base_median": float(np.median(out["base"])), "variant_median": float(np.median(out["variant"]))}
    r["speedup"] = r["variant_median"] / r["base_median"]
    return r


def main():
    if sys.argv[1] == "bench":  # bench VARIANT.json
        r = bench_mlx([tuple(u) for u in json.load(open(sys.argv[2]))["units"]]); r["engine"] = "mlx-q8 vs mlx-q8+" + os.path.basename(sys.argv[2])
        print(json.dumps(r))
        with open(os.path.join(ROOT, "weights/results/bench.jsonl"), "a") as fh:
            fh.write(json.dumps(r) + "\n")
        return
    if sys.argv[1] == "sweep":  # sweep KINDS(comma) OUT.jsonl
        mx.set_wired_limit(int(110e9))
        model = M.build("bf16"); model.set_dtype(mx.float32); sw = Swapper(model)
        sweep(model, sw, sys.argv[2].split(","), None, sys.argv[3])
        return
    if sys.argv[1] == "stack":  # stack SWEEP.jsonl BUDGET [BUDGET...] -> greedy sets, evaluated
        rows = [json.loads(l) for l in open(sys.argv[2])]
        mx.set_wired_limit(int(110e9))
        model = M.build("bf16"); model.set_dtype(mx.float32); sw = Swapper(model)
        if os.environ.get("NM5_SORT") == "top1":  # rank by flips+KL per GB, budget still on summed KL
            rows.sort(key=lambda r: (max(1 - r["top1"], 1e-4) + 2 * r["kl"]) / r["saved_gb"])
        else:
            rows.sort(key=lambda r: max(r["kl"], 1e-6) / r["saved_gb"])
        for budget in map(float, sys.argv[3:]):
            sel, acc = [], 0.0
            for r in rows:
                if budget < 0:  # negative = threshold mode: every unit whose single-swap KL <= |budget|
                    if r["kl"] <= -budget:
                        sel.append((r["kind"], r["L"], r["n"])); acc += r["kl"]
                    continue
                if acc + r["kl"] > budget:
                    continue
                sel.append((r["kind"], r["L"], r["n"])); acc += r["kl"]
            res = stack(model, sw, sel)
            res.update(variant=f"greedy budget {budget} sort={os.environ.get('NM5_SORT', 'kl')}", predicted_kl=acc, n_units=len(sel),
                       saved_gb=sum(r["saved_gb"] for r in rows if (r["kind"], r["L"], r["n"]) in sel), units=sel,
                       gate_pass=res["top1"] >= 0.98 and res["kl"] <= 0.005)
            print(json.dumps(res), flush=True)
            with open(os.path.join(ROOT, "weights/results/variants.jsonl"), "a") as fh:
                fh.write(json.dumps(res) + "\n")
        return
    variants = sys.argv[1:]
    mx.set_wired_limit(int(110e9))
    model = M.build("bf16")
    model.set_dtype(mx.float32)
    sw = Swapper(model)
    os.makedirs(os.path.join(ROOT, "weights/results"), exist_ok=True)
    for v in variants:
        t0 = time.time()
        for p in v.split("+"):
            if p != "base":
                sw.apply(p)
        tq = time.time() - t0
        r = evaluate(model)
        r.update(variant=v, gate_pass=r["top1"] >= 0.98 and r["kl"] <= 0.005, quant_s=round(tq), eval_s=round(time.time() - t0 - tq))
        print(json.dumps(r), flush=True)
        with open(os.path.join(ROOT, "weights/results/variants.jsonl"), "a") as fh:
            fh.write(json.dumps(r) + "\n")
        sw.restore()
        if len(sw.cache) and v.count("+") == 0:
            pass  # keep cache: stacked variants reuse it


if __name__ == "__main__":
    main()
