"""MLX baseline for Nemotron 3.5 Super VL (LM only), loading the modelopt NVFP4/FP8 checkpoint directly.

NVFP4 tensors are used natively (MLX mode="nvfp4", group 16, e4m3 scales, bytes copied verbatim;
MLX global_scale = weight_scale_2 * 448 * 6, verified by ref/nvfp4_mlx_probe.py).
FP8 tensors (mamba in/out, attention, lm_head): --fp8 bf16 (exact dequant, default) or q8
(MLX affine 8-bit g64, ~same bytes as FP8, NOT exact).

usage (ref/.venv/bin/python):
  ref/mlx_nemotron.py gen   --prompt "..." [--n 64] [--fp8 bf16|q8]
  ref/mlx_nemotron.py bench [--n 128] [--prompt-len 128] [--fp8 ...]       -> JSON line
  ref/mlx_nemotron.py golden --out eval/golden/x.npz --ids-file f.json      -> logits for every position
"""
import argparse, glob, json, math, os, struct, sys, time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import nemotron_h
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("NEMO_MODEL", os.path.join(ROOT, "models/nemotron-nvfp4"))
FP4_GS = 448.0 * 6.0
DT = {"BF16": mx.bfloat16, "F32": mx.float32}


class NVFP4Linear(nn.Module):
    def __init__(self, w, s, g):
        super().__init__()
        self.weight, self.scales, self.global_scale = w, s, g
        self.freeze()

    def __call__(self, x):
        return mx.quantized_matmul(x, self.weight, self.scales, None, transpose=True, group_size=16,
                                   bits=4, mode="nvfp4", global_scale=self.global_scale)


def st_index(model_dir):
    """name -> (file, dtype, shape, offset, nbytes) from safetensors headers (no data read)."""
    idx = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            idx[k] = (f, v["dtype"], v["shape"], 8 + n + a, b - a)
    return idx


class Reader:
    def __init__(self, model_dir):
        self.idx = st_index(model_dir)
        self.mm = {}

    def raw(self, k):
        f, dt, shape, off, nb = self.idx[k]
        if f not in self.mm:
            self.mm[f] = np.memmap(f, dtype=np.uint8, mode="r")
        return np.asarray(self.mm[f][off:off + nb]), dt, shape

    def get(self, k):
        b, dt, shape = self.raw(k)
        if dt in ("U8", "F8_E4M3"):
            return mx.array(b.reshape(shape))
        if dt == "BF16":
            return mx.array(b.view(np.uint16).reshape(shape)).view(mx.bfloat16)
        if dt == "F32":
            return mx.array(b.view(np.float32).reshape(shape))
        raise ValueError(dt)

    def scalar(self, k):
        b, _, _ = self.raw(k)
        return float(b.view(np.float32)[0])


class FP8Linear(nn.Module):
    """e4m3 values held exactly in bf16; per-tensor scale applied to the output (exact dequant)."""
    def __init__(self, w, s):
        super().__init__()
        self.weight, self.scale = w, s

    def to_q8(self):  # MLX affine 8-bit g64: ~FP8 bytes (8.5 bpw), not exact
        self.weight, self.scales, self.biases = mx.quantize(self.weight, 64, 8)

    def __call__(self, x):
        if "scales" in self:
            y = mx.quantized_matmul(x, self.weight, self.scales, self.biases, transpose=True, group_size=64, bits=8)
        else:
            y = x @ self.weight.T
        return y * self.scale


def fp8_linear(r, p):
    return FP8Linear(mx.from_fp8(r.get(p + ".weight"), dtype=mx.bfloat16), mx.array(r.scalar(p + ".weight_scale"), mx.float32))


def build(fp8="bf16", model_dir=MODEL, n_layers=None):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))["llm_config"]
    if n_layers:  # truncated model for layer-by-layer validation against ref/np_ref.py
        cfg = dict(cfg, layers_block_type=cfg["layers_block_type"][:n_layers])
    tsl = cfg.get("time_step_limit")  # config encodes inf as {"__float__": "Infinity"}
    if tsl:
        cfg = dict(cfg, time_step_limit=tuple(float(v["__float__"]) if isinstance(v, dict) else float(v) for v in tsl))
    args = nemotron_h.ModelArgs.from_dict(cfg)
    model = nemotron_h.Model(args)
    r = Reader(model_dir)
    P = "language_model."
    E = args.n_routed_experts
    weights = []
    t0 = time.time()
    for L, blk in enumerate(model.backbone.layers):
        pre = f"{P}backbone.layers.{L}."
        weights.append((f"backbone.layers.{L}.norm.weight", r.get(pre + "norm.weight")))
        m = pre + "mixer."
        if blk.block_type == "M":
            for n in ["A_log", "D", "dt_bias", "conv1d.bias", "norm.weight"]:
                weights.append((f"backbone.layers.{L}.mixer.{n}", r.get(m + n)))
            cw = r.get(m + "conv1d.weight")  # [C,1,4] -> mlx [C,4,1]
            weights.append((f"backbone.layers.{L}.mixer.conv1d.weight", cw.moveaxis(2, 1)))
            for n in ["in_proj", "out_proj"]:
                setattr(blk.mixer, n, fp8_linear(r, m + n))
        elif blk.block_type == "*":
            for n in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                setattr(blk.mixer, n, fp8_linear(r, m + n))
        elif blk.block_type == "E":
            mx_ = blk.mixer
            weights.append((f"backbone.layers.{L}.mixer.gate.weight", r.get(m + "gate.weight").astype(mx.float32)))
            for n in ["gate.e_score_correction_bias", "fc1_latent_proj.weight",
                      "fc2_latent_proj.weight"]:
                weights.append((f"backbone.layers.{L}.mixer.{n}", r.get(m + n)))
            for hf, ml in [("up_proj", "fc1"), ("down_proj", "fc2")]:
                ws = [r.get(f"{m}experts.{e}.{hf}.weight") for e in range(E)]
                ss = [r.get(f"{m}experts.{e}.{hf}.weight_scale") for e in range(E)]
                gs = [r.scalar(f"{m}experts.{e}.{hf}.weight_scale_2") * FP4_GS for e in range(E)]
                W = mx.stack(ws)
                q = QuantizedSwitchLinear(16, 16, 1, bias=False, group_size=16, bits=4, mode="nvfp4")
                q.weight = W.view(mx.uint32)
                q.scales = mx.stack(ss)
                q.global_scale = mx.array(np.array(gs, np.float32))
                setattr(mx_.switch_mlp, ml, q)
                mx.eval(q.weight, q.scales)
            for n in ["up_proj", "down_proj"]:
                p = f"{m}shared_experts.{n}"
                lin = NVFP4Linear(r.get(p + ".weight").view(mx.uint32), r.get(p + ".weight_scale"),
                                  mx.array(np.float32(r.scalar(p + ".weight_scale_2") * FP4_GS)))
                setattr(mx_.shared_experts, n, lin)
        if L % 8 == 0:
            mx.eval([w for _, w in weights])
            print(f"  loaded layer {L} ({time.time()-t0:.0f}s)", file=sys.stderr)
    weights.append(("backbone.embeddings.weight", r.get(P + "backbone.embeddings.weight")))
    if not n_layers:
        weights.append(("backbone.norm_f.weight", r.get(P + "backbone.norm_f.weight")))
        model.lm_head = fp8_linear(r, P + "lm_head")
    model.load_weights(weights, strict=False)
    if fp8 == "q8":
        for _, mod in model.named_modules():
            if isinstance(mod, FP8Linear):
                mod.to_q8()
    mx.eval(model.parameters())
    print(f"  model ready in {time.time()-t0:.0f}s, active mem {mx.get_active_memory()/1e9:.1f} GB",
          file=sys.stderr)
    return model


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def forward_all(model, ids):
    """Prefill ids, return fp32 logits [T, V] for every position."""
    cache = model.make_cache()
    out = model(mx.array(ids)[None], cache=cache)
    return np.array(out[0].astype(mx.float32)), cache


def decode(model, ids, n, cache=None):
    cache = cache or model.make_cache()
    logits = model(mx.array(ids)[None], cache=cache)[:, -1]
    toks, tl = [], []
    for _ in range(n):
        t = mx.argmax(logits, axis=-1)
        mx.async_eval(t)
        toks.append(t)
        logits = model(t[:, None], cache=cache)[:, -1]
    return [int(t.item()) for t in toks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "bench", "golden", "dump"])
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--fp8", default="bf16", choices=["bf16", "q8"])
    ap.add_argument("--act", default=None, choices=["bf16", "fp32"], help="activation dtype (golden default fp32)")
    ap.add_argument("--ids-file")
    ap.add_argument("--out")
    ap.add_argument("--gen", type=int, default=32, help="golden: greedy tokens appended after prompt")
    a = ap.parse_args()
    mx.set_wired_limit(int(110e9))
    model = build(a.fp8)
    if (a.act or ("fp32" if a.cmd == "golden" else "bf16")) == "fp32":
        model.set_dtype(mx.float32)
    if a.cmd == "gen":
        tok = tokenizer()
        ids = tok.apply_chat_template([{"role": "user", "content": a.prompt}], add_generation_prompt=True,
                                        tokenize=True, return_dict=False)
        t0 = time.time(); out = decode(model, ids, a.n); dt = time.time() - t0
        print(tok.decode(out)); print(f"{a.n/dt:.2f} tok/s incl. prefill", file=sys.stderr)
    elif a.cmd == "bench":
        ids = [int(v) for v in np.random.default_rng(0).integers(1000, 100000, a.prompt_len)]
        decode(model, ids[:16], 4)  # warm
        cache = model.make_cache()
        t0 = time.perf_counter(); l = model(mx.array(ids)[None], cache=cache); mx.eval(l)
        tp = time.perf_counter() - t0
        t = mx.argmax(l[:, -1], -1); mx.eval(t)
        t0 = time.perf_counter()
        for _ in range(a.n):
            l = model(t[:, None], cache=cache)[:, -1]
            t = mx.argmax(l, -1)
            mx.eval(t)
        td = time.perf_counter() - t0
        print(json.dumps({"engine": f"mlx-{a.fp8}", "prompt_tokens": a.prompt_len, "gen_tokens": a.n,
                          "prefill_tok_s": a.prompt_len / tp, "decode_tok_s": a.n / td,
                          "peak_mem_gb": mx.get_peak_memory() / 1e9}))
    elif a.cmd == "dump":  # candidate logits for eval/run.py check: golden ids -> <out>/<name>.f32
        os.makedirs(a.out, exist_ok=True)
        for f in sorted(glob.glob(os.path.join(ROOT, "eval/golden/*.npz"))):
            ids = [int(v) for v in np.load(f)["ids"]]
            logits, _ = forward_all(model, ids)
            logits.astype(np.float32).tofile(os.path.join(a.out, os.path.basename(f)[:-4] + ".f32"))
    else:
        files = sorted(glob.glob(os.path.join(a.ids_file, "*.json"))) if os.path.isdir(a.ids_file) else [a.ids_file]
        for f in files:
            ids = json.load(open(f))
            out = decode(model, ids, a.gen) if a.gen else []
            full = ids + out
            logits, _ = forward_all(model, full)
            dst = os.path.join(a.out, os.path.basename(f)[:-5] + ".npz") if os.path.isdir(a.out) else a.out
            np.savez_compressed(dst, ids=np.array(full, np.int32), n_prompt=len(ids),
                                logits=logits.astype(np.float32), top1=logits.argmax(-1).astype(np.int32))
            print(f"wrote {dst}: {len(full)} positions", file=sys.stderr)


if __name__ == "__main__":
    main()
