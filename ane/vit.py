# RADIO ViT-H/16 vision tower (+ final LN, pixel shuffle, mlp1 projector) as a Core ML program for the ANE.
# Public Core ML only (coremltools MIL builder). Layout: activations [1, C, 1, T] (channels-first), linears as 1x1 conv,
# attention per query chunk (bounded score tensors). Mirrors engine/vision.c exactly.
# usage: uv run --project bench/ane python ane/vit.py build ROWS COLS [--wq int8|fp16] [--qc 512] [--upto L] [--noproj]
#        uv run --project bench/ane python ane/vit.py run ROWS COLS PIX.f32 REF.emb.f32 [--cu ane|gpu|cpu|all] [--n 3]
import json, os, struct, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CK = os.path.join(ROOT, "models/nemotron-nvfp4")
OUT = os.path.join(ROOT, "bench/ane/models")
VP = "vision_model.radio_model.model"


class ST:
    """Minimal safetensors reader (bf16/f32 -> f32 numpy)."""
    def __init__(self):
        self.ix = json.load(open(os.path.join(CK, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}

    def get(self, k):
        f = os.path.join(CK, self.ix[k])
        if f not in self.hdr:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.hdr[f] = (8 + n, json.loads(fh.read(n)))
        base, h = self.hdr[f]
        e = h[k]; a, b = e["data_offsets"]
        with open(f, "rb") as fh:
            fh.seek(base + a); raw = fh.read(b - a)
        if e["dtype"] == "BF16":
            v = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif e["dtype"] == "F32":
            v = np.frombuffer(raw, np.float32)
        else:
            raise ValueError(e["dtype"])
        return v.reshape(e["shape"]).copy()


def cfg():
    c = json.load(open(os.path.join(CK, "config.json")))
    return c, c["vision_config"]


def bilinear(inp, oh, ow):  # [ih, iw, C] -> [oh, ow, C], torch align_corners=False (as vision.c)
    ih, iw, C = inp.shape
    out = np.empty((oh, ow, C), np.float32)
    for y in range(oh):
        sy = max((y + 0.5) * ih / oh - 0.5, 0.0); y0 = int(sy); y1 = min(y0 + 1, ih - 1); ly = sy - y0
        for x in range(ow):
            sx = max((x + 0.5) * iw / ow - 0.5, 0.0); x0 = int(sx); x1 = min(x0 + 1, iw - 1); lx = sx - x0
            out[y, x] = (1 - ly) * ((1 - lx) * inp[y0, x0] + lx * inp[y0, x1]) + ly * ((1 - lx) * inp[y1, x0] + lx * inp[y1, x1])
    return out


def prep(st, pix, rows, cols):
    """pix [3, H, W] in [0,1] -> patches [PD, npt] (c,py,px order), x0 [C, T] (cls/registers + pos; patch rows = pos)."""
    c, vc = cfg(); P = vc["patch_size"]
    mean = np.array(c["norm_mean"], np.float32)[:, None, None]; std = np.array(c["norm_std"], np.float32)[:, None, None]
    p = (pix - mean) / std
    pt = p.reshape(3, rows, P, cols, P).transpose(1, 3, 0, 2, 4).reshape(rows * cols, 3 * P * P)
    pos = st.get(f"{VP}.patch_generator.pos_embed").reshape(-1, vc["hidden_size"])
    S = int(round(np.sqrt(pos.shape[0]))); md = max(rows, cols)
    p1 = bilinear(pos.reshape(S, S, -1), md, md)[:rows, :cols].reshape(rows * cols, -1)
    cls = st.get(f"{VP}.patch_generator.cls_token.token").reshape(-1, vc["hidden_size"])
    x0 = np.concatenate([cls, p1], 0)
    return np.ascontiguousarray(pt.T), np.ascontiguousarray(x0.T)


def build(rows, cols, wq="fp16", qc=512, upto=None, proj=True, name=None, att="qk"):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    st = ST(); c, vc = cfg()
    C = vc["hidden_size"]; NH = vc["num_attention_heads"]; hd = C // NH; NL = vc["num_hidden_layers"] if upto is None else upto
    P = vc["patch_size"]; PD = 3 * P * P; pre = vc["num_cls_tokens"] + vc["num_registers"]; eps = vc["layer_norm_eps"]
    npt = rows * cols; T = pre + npt
    W = lambda k: st.get(k).astype(np.float16)
    cw = lambda w: w.reshape(w.shape[0], w.shape[1], 1, 1)
    emb = W(f"{VP}.patch_generator.embedder.weight")
    L = []
    for i in range(NL):
        b = f"{VP}.blocks.{i}"
        L.append({k: W(f"{b}.{k}") for k in ["norm1.weight", "norm1.bias", "attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight",
                                               "attn.proj.bias", "norm2.weight", "norm2.bias", "mlp.fc1.weight", "mlp.fc1.bias",
                                               "mlp.fc2.weight", "mlp.fc2.bias"]})
    fw, fb = W("vision_projector.vision_final_layernorm.weight"), W("vision_projector.vision_final_layernorm.bias")
    pn, l1, l2 = W("mlp1.0.weight"), W("mlp1.1.weight"), W("mlp1.3.weight")
    chunks = [(s, min(qc, T - s)) for s in range(0, T, qc)]
    sc = np.float16(1.0 / np.sqrt(hd))

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, PD, 1, npt), dtype=types.fp16),
                             mb.TensorSpec(shape=(1, C, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(patches, x0):
        e = mb.conv(x=patches, weight=cw(emb))
        e = mb.pad(x=e, pad=[0, 0, pre, 0], mode="constant", constant_val=np.float16(0))
        x = mb.add(x=x0, y=e)
        for l in L:
            h = mb.layer_norm(x=x, axes=[1], gamma=l["norm1.weight"], beta=l["norm1.bias"], epsilon=np.float16(eps))
            qkv = mb.conv(x=h, weight=cw(l["attn.qkv.weight"]), bias=l["attn.qkv.bias"])
            qkv = mb.reshape(x=qkv, shape=[3, NH, hd, T])
            q = mb.mul(x=mb.squeeze(x=mb.slice_by_index(x=qkv, begin=[0, 0, 0, 0], end=[1, NH, hd, T]), axes=[0]), y=sc)
            k = mb.squeeze(x=mb.slice_by_index(x=qkv, begin=[1, 0, 0, 0], end=[2, NH, hd, T]), axes=[0])
            v = mb.squeeze(x=mb.slice_by_index(x=qkv, begin=[2, 0, 0, 0], end=[3, NH, hd, T]), axes=[0])
            outs = []
            for s, n in chunks:
                qs = mb.slice_by_index(x=q, begin=[0, 0, s], end=[NH, hd, s + n])           # [NH, hd, n]
                if att == "kq":   # scores [NH, T, n], softmax over keys on axis 1 (no transposed outputs)
                    pr = mb.softmax(x=mb.matmul(x=k, y=qs, transpose_x=True), axis=1)
                    outs.append(mb.matmul(x=v, y=pr))                                          # [NH, hd, n]
                else:
                    sco = mb.matmul(x=qs, y=k, transpose_x=True)                               # [NH, n, T]
                    pr = mb.softmax(x=sco, axis=-1)
                    outs.append(mb.matmul(x=v, y=pr, transpose_y=True))                        # [NH, hd, n]
            a = outs[0] if len(outs) == 1 else mb.concat(values=outs, axis=2)
            a = mb.reshape(x=a, shape=[1, C, 1, T])
            x = mb.add(x=x, y=mb.conv(x=a, weight=cw(l["attn.proj.weight"]), bias=l["attn.proj.bias"]))
            h = mb.layer_norm(x=x, axes=[1], gamma=l["norm2.weight"], beta=l["norm2.bias"], epsilon=np.float16(eps))
            h = mb.gelu(x=mb.conv(x=h, weight=cw(l["mlp.fc1.weight"]), bias=l["mlp.fc1.bias"]), mode="EXACT")
            x = mb.add(x=x, y=mb.conv(x=h, weight=cw(l["mlp.fc2.weight"]), bias=l["mlp.fc2.bias"]))
        if not proj:
            return x
        f = mb.slice_by_index(x=x, begin=[0, 0, 0, pre], end=[1, C, 1, T])
        f = mb.layer_norm(x=f, axes=[1], gamma=fw, beta=fb, epsilon=np.float16(eps))
        # pixel shuffle: ps[(rr*2+cc)*C + c, i*oc + j] = f[c, (2i+rr)*cols + 2j+cc]
        f = mb.reshape(x=f, shape=[C, rows // 2, 2, cols // 2, 2])
        f = mb.transpose(x=f, perm=[2, 4, 0, 1, 3])
        f = mb.reshape(x=f, shape=[1, 4 * C, 1, npt // 4])
        ms = mb.reduce_mean(x=mb.mul(x=f, y=f), axes=[1], keep_dims=True)
        f = mb.mul(x=f, y=mb.rsqrt(x=ms, epsilon=np.float16(1e-5)))
        f = mb.mul(x=f, y=pn.reshape(1, -1, 1, 1))
        h = mb.relu(x=mb.conv(x=f, weight=cw(l1)))
        h = mb.mul(x=h, y=h)
        return mb.conv(x=h, weight=cw(l2))

    m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                   minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
    if wq == "int8":
        from coremltools.optimize.coreml import OptimizationConfig, OpLinearQuantizerConfig, linear_quantize_weights
        m = linear_quantize_weights(m, OptimizationConfig(global_config=OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel")))
    name = name or f"vit_{rows}x{cols}_{wq}_q{qc}" + (f"_L{upto}" if upto is not None else "") + ("" if proj else "_noproj") + ("" if att == "qk" else "_" + att)
    p = os.path.join(OUT, name + ".mlpackage"); os.makedirs(OUT, exist_ok=True); m.save(p)
    print("saved", p)
    return p


CU = {"ane": "CPU_AND_NE", "gpu": "CPU_AND_GPU", "cpu": "CPU_ONLY", "all": "ALL"}


def run(rows, cols, pixf, ref, cu="ane", n=3, name=None, wq="fp16", qc=512):
    import coremltools as ct
    name = name or f"vit_{rows}x{cols}_{wq}_q{qc}"
    st = ST(); P = 16
    pix = np.fromfile(pixf, np.float32).reshape(3, rows * P, cols * P)
    pt, x0 = prep(st, pix, rows, cols)
    t = time.time()
    m = ct.models.MLModel(os.path.join(OUT, name + ".mlpackage"), compute_units=getattr(ct.ComputeUnit, CU[cu]))
    print(f"load+compile {time.time() - t:.1f} s")
    inp = {"patches": pt[None, :, None, :].astype(np.float16), "x0": x0[None, :, None, :].astype(np.float16)}
    ts = []
    for _ in range(n):
        t = time.time(); o = m.predict(inp); ts.append(time.time() - t)
    y = list(o.values())[0].astype(np.float32).reshape(-1, o[list(o)[0]].shape[-1]).T  # [nout, HO]
    print(f"{cu}: predict ms {[round(x * 1e3, 1) for x in ts]} best {min(ts) * 1e3:.1f}")
    if ref:
        r = np.fromfile(ref, np.float32).reshape(y.shape)
        print(f"rel L2 vs ref: {np.linalg.norm(y - r) / np.linalg.norm(r):.3e}  max|d| {np.abs(y - r).max():.3e}")
    return y


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    if a[0] == "build":
        build(int(a[1]), int(a[2]), wq=opt("--wq", "fp16"), qc=int(opt("--qc", 512)),
              upto=int(opt("--upto", -1)) if "--upto" in a else None, proj="--noproj" not in a, att=opt("--att", "qk"))
    elif a[0] == "run":
        run(int(a[1]), int(a[2]), a[3], a[4] if len(a) > 4 and not a[4].startswith("--") else None, cu=opt("--cu", "ane"),
            n=int(opt("--n", 3)), name=opt("--name", None), wq=opt("--wq", "fp16"), qc=int(opt("--qc", 512)))
