"""Independent fp32 numpy reference forward of the Nemotron 3.5 Super LM, straight from the modelopt
safetensors (formulas from CONTRACT.md, no MLX/torch). Slow but exact-ish; used as golden ground truth
for a few short sequences and to validate the MLX baseline layer by layer.

usage: ref/.venv/bin/python ref/np_ref.py --ids 1,2,3 [--layers N] [--out f.npz]
  --layers N : run only the first N blocks and save the hidden state (no final norm/lm_head)
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlx_nemotron import MODEL, Reader  # header/mmap reader only (pure numpy path)

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
_u = np.arange(256)
_e, _m = (_u >> 3) & 15, _u & 7
E4M3 = (np.where(_u & 0x80, -1.0, 1.0) * np.where(_e == 0, _m / 8 * 2.0 ** -6, (1 + _m / 8) * 2.0 ** (_e - 7))).astype(np.float32)
E4M3[0x7F] = E4M3[0xFF] = np.nan


class R:
    def __init__(self):
        self.r = Reader(MODEL)

    def arr(self, k):
        b, dt, shape = self.r.raw(k)
        if dt == "BF16":
            return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dt == "F32":
            return b.view(np.float32).reshape(shape)
        return b.reshape(shape)

    def s(self, k):
        return float(self.arr(k).reshape(-1)[0])

    def fp8(self, p):
        return E4M3[self.arr(p + ".weight")] * self.s(p + ".weight_scale")

    def nvfp4(self, p):
        q = self.arr(p + ".weight")
        w = np.stack([E2M1[q & 15], E2M1[q >> 4]], -1).reshape(q.shape[0], -1)
        sc = np.repeat(E4M3[self.arr(p + ".weight_scale")], 16, axis=1)
        return w * sc * self.s(p + ".weight_scale_2")


def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1 + np.exp(-x))


def mamba(r, m, x, c):
    H, P, N, G, K = c["mamba_num_heads"], c["mamba_head_dim"], c["ssm_state_size"], c["n_groups"], c["conv_kernel"]
    T = x.shape[0]; I = H * P
    zxbcdt = x @ r.fp8(m + "in_proj").T
    z, xBC, dt = zxbcdt[:, :I], zxbcdt[:, I:2 * I + 2 * G * N], zxbcdt[:, 2 * I + 2 * G * N:]
    cw = r.arr(m + "conv1d.weight")[:, 0, :]; cb = r.arr(m + "conv1d.bias")
    pad = np.concatenate([np.zeros((K - 1, xBC.shape[1]), np.float32), xBC])
    conv = np.stack([(pad[t:t + K] * cw.T).sum(0) for t in range(T)]) + cb
    conv = silu(conv)
    xs, B, C = conv[:, :I].reshape(T, H, P), conv[:, I:I + G * N].reshape(T, G, N), conv[:, I + G * N:].reshape(T, G, N)
    A = -np.exp(r.arr(m + "A_log")); D = r.arr(m + "D")
    dt = np.logaddexp(0, dt + r.arr(m + "dt_bias"))  # softplus, time_step_limit (0, inf)
    S = np.zeros((H, P, N), np.float32); y = np.zeros((T, H, P), np.float32)
    hg = np.arange(H) // (H // G)
    for t in range(T):
        S = S * np.exp(dt[t] * A)[:, None, None] + (dt[t][:, None, None] * xs[t][:, :, None]) * B[t][hg][:, None, :]
        y[t] = (S * C[t][hg][:, None, :]).sum(-1) + D[:, None] * xs[t]
    y = y.reshape(T, I) * silu(z)
    gs = I // G
    y = rms(y.reshape(T, G, gs), 1.0, c["layer_norm_epsilon"]).reshape(T, I) * r.arr(m + "norm.weight")
    return y @ r.fp8(m + "out_proj").T


def attention(r, m, x, c):
    T = x.shape[0]; nh, kvh, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    q = (x @ r.fp8(m + "q_proj").T).reshape(T, nh, hd)
    k = (x @ r.fp8(m + "k_proj").T).reshape(T, kvh, hd)
    v = (x @ r.fp8(m + "v_proj").T).reshape(T, kvh, hd)
    rep = nh // kvh
    k, v = np.repeat(k, rep, 1), np.repeat(v, rep, 1)
    s = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd)
    s = s + np.triu(np.full((T, T), -np.inf, np.float32), 1)
    s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    o = np.einsum("hts,shd->thd", s, v).reshape(T, nh * hd)
    return o @ r.fp8(m + "o_proj").T


def moe(r, m, x, c, route_log=None):
    logits = x @ r.arr(m + "gate.weight").T
    s = 1 / (1 + np.exp(-logits))
    choice = s + r.arr(m + "gate.e_score_correction_bias")
    k = c["num_experts_per_tok"]
    top = np.argsort(-choice, -1)[:, :k]
    w = np.take_along_axis(s, top, -1)
    w = w / (w.sum(-1, keepdims=True) + 1e-20) * c["routed_scaling_factor"]
    if route_log is not None:
        route_log.append(top)
    lat = x @ r.arr(m + "fc1_latent_proj.weight").T
    out = np.zeros_like(lat)
    for e in np.unique(top):
        rows, slot = np.nonzero(top == e)
        h = lat[rows] @ r.nvfp4(f"{m}experts.{e}.up_proj").T
        h = np.maximum(h, 0) ** 2
        out[rows] += (h @ r.nvfp4(f"{m}experts.{e}.down_proj").T) * w[rows, slot][:, None]
    y = out @ r.arr(m + "fc2_latent_proj.weight").T
    h = np.maximum(x @ r.nvfp4(m + "shared_experts.up_proj").T, 0) ** 2
    return y + h @ r.nvfp4(m + "shared_experts.down_proj").T


def forward(ids, n_layers=None, verbose=True):
    c = json.load(open(os.path.join(MODEL, "config.json")))["llm_config"]
    r = R(); P = "language_model.backbone."
    x = r.arr(P + "embeddings.weight")[np.array(ids)].astype(np.float32)
    types = c["layers_block_type"][:n_layers] if n_layers else c["layers_block_type"]
    routes = []
    t0 = time.time()
    for L, ty in enumerate(types):
        m = f"{P}layers.{L}.mixer."
        h = rms(x, r.arr(f"{P}layers.{L}.norm.weight"), c["layer_norm_epsilon"])
        x = x + {"mamba": mamba, "attention": attention}.get(ty, lambda *a: moe(*a, route_log=routes))(r, m, h, c)
        if verbose and L % 8 == 0:
            print(f"  layer {L} {ty} {time.time()-t0:.0f}s |x|={np.abs(x).max():.3g}", file=sys.stderr)
    if n_layers:
        return x, None, routes
    x = rms(x, r.arr(P + "norm_f.weight"), c["layer_norm_epsilon"])
    return x, x @ r.fp8("language_model.lm_head").T, routes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    ids = [int(t) for t in a.ids.split(",")]
    h, logits, routes = forward(ids, a.layers)
    if logits is not None:
        print("top1:", logits.argmax(-1).tolist())
    if a.out:
        np.savez_compressed(a.out, ids=np.array(ids, np.int32), hidden=h,
                            logits=logits if logits is not None else np.zeros(0),
                            routes=np.stack(routes) if routes else np.zeros(0))
