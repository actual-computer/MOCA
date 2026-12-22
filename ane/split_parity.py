# Parity of a row-split vision tower: numpy fp32 tower (== engine C/Metal tower) where the MLP block of the last
# NA rows of every layer runs on the ANE (Core ML fp16, real weights, one compiled model per layer), the rest in fp32.
# Answers: does a GPU(fp32)/ANE(fp16) MLP row split keep rel L2 < 1e-4 vs the reference embedding?
# usage: python ane/split_parity.py NA [--mode mlp|none]   (1280x800 test image, ref = cua-eval/out/vp_app_1280.emb.f32)
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vit import ST, prep, cfg, VP, OUT, ROOT


NA = int(sys.argv[1]); mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "mlp"
rows, cols = 50, 80
st = ST(); c, vc = cfg()
C = vc["hidden_size"]; NH = vc["num_attention_heads"]; hd = C // NH; NL = vc["num_hidden_layers"]; eps = vc["layer_norm_eps"]
pre = vc["num_cls_tokens"] + vc["num_registers"]
pix = np.fromfile(os.path.join(ROOT, "cua-eval/out/vp_app_1280.f32"), np.float32).reshape(3, rows * 16, cols * 16)
pt, x0 = prep(st, pix, rows, cols)
T = x0.shape[1]
ref = np.fromfile(os.path.join(ROOT, "cua-eval/out/vp_app_1280.emb.f32"), np.float32).reshape(-1, 4096)


def ln(x, w, b):
    mu = x.mean(1, keepdims=True); v = ((x - mu) ** 2).mean(1, keepdims=True)
    return (x - mu) / np.sqrt(v + eps) * w + b


import scipy.special as sp  # erf for exact gelu


def gelu(x): return 0.5 * x * (1 + sp.erf(x * 0.7071067811865476))


def ane_mlp_models():
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    ms = []
    for i in range(NL):
        p = os.path.join(OUT, f"split_mlp_L{i}_{NA}.mlpackage")
        if not os.path.exists(p):
            b = f"{VP}.blocks.{i}"; g = lambda k: st.get(f"{b}.{k}").astype(np.float16)
            n2w, n2b, w1, b1, w2, b2 = g("norm2.weight"), g("norm2.bias"), g("mlp.fc1.weight"), g("mlp.fc1.bias"), g("mlp.fc2.weight"), g("mlp.fc2.bias")

            @mb.program(input_specs=[mb.TensorSpec(shape=(1, C, 1, NA), dtype=types.fp16)], opset_version=ct.target.macOS15)
            def prog(x):   # returns the MLP delta (residual add stays in fp32 on the caller side)
                h = mb.layer_norm(x=x, axes=[1], gamma=n2w, beta=n2b, epsilon=np.float16(eps))
                h = mb.gelu(x=mb.conv(x=h, weight=w1[:, :, None, None], bias=b1), mode="EXACT")
                return mb.conv(x=h, weight=w2[:, :, None, None], bias=b2)
            m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                           minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
            m.save(p)
        ms.append(ct.models.MLModel(p, compute_units=ct.ComputeUnit.CPU_AND_NE))
    return ms


ms = ane_mlp_models() if mode == "mlp" else None
x = x0.T.astype(np.float32).copy()                              # [T, C]
emb = st.get(f"{VP}.patch_generator.embedder.weight")
x[pre:] += pt.T @ emb.T
t0 = time.time(); ane_ms = []
for i in range(NL):
    b = f"{VP}.blocks.{i}"; g = lambda k: st.get(f"{b}.{k}")
    h = ln(x, g("norm1.weight"), g("norm1.bias"))
    qkv = h @ g("attn.qkv.weight").T + g("attn.qkv.bias")
    q, k, v = [qkv[:, j * C:(j + 1) * C].reshape(T, NH, hd).transpose(1, 0, 2) for j in range(3)]
    att = np.empty((NH, T, hd), np.float32)
    for hh in range(NH):
        s = q[hh] @ k[hh].T / np.sqrt(hd); s -= s.max(1, keepdims=True); e = np.exp(s); e /= e.sum(1, keepdims=True)
        att[hh] = e @ v[hh]
    x += att.transpose(1, 0, 2).reshape(T, C) @ g("attn.proj.weight").T + g("attn.proj.bias")
    nG = T - NA if ms else T
    h = ln(x[:nG], g("norm2.weight"), g("norm2.bias"))
    d = gelu(h @ g("mlp.fc1.weight").T + g("mlp.fc1.bias")) @ g("mlp.fc2.weight").T + g("mlp.fc2.bias")
    if ms:
        tt = time.time()
        o = ms[i].predict({"x": x[nG:].T[None, :, None, :].astype(np.float16)})
        ane_ms.append((time.time() - tt) * 1e3)
        da = list(o.values())[0].astype(np.float32).reshape(C, NA).T
        x[nG:] += da
    x[:nG] += d
f = ln(x[pre:], st.get("vision_projector.vision_final_layernorm.weight"), st.get("vision_projector.vision_final_layernorm.bias"))
ps = f.reshape(rows // 2, 2, cols // 2, 2, C).transpose(0, 2, 1, 3, 4).reshape(-1, 4 * C)
ps = ps / np.sqrt((ps ** 2).mean(1, keepdims=True) + 1e-5) * st.get("mlp1.0.weight")
hp = np.maximum(ps @ st.get("mlp1.1.weight").T, 0); y = (hp * hp) @ st.get("mlp1.3.weight").T
print(f"mode={mode} NA={NA if ms else 0} of T={T}: rel L2 vs ref {np.linalg.norm(y - ref) / np.linalg.norm(ref):.3e}  "
      f"(numpy {time.time() - t0:.0f} s; ANE MLP call ms median {np.median(ane_ms) if ane_ms else 0:.2f})")
