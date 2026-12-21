"""Write a tiny random checkpoint in the exact modelopt format/naming of the real one (models/tiny/),
then check ref/np_ref.py (numpy) and ref/mlx_nemotron.py (MLX baseline) agree on it.
usage: ref/.venv/bin/python ref/tiny_check.py"""
import json, os, subprocess, sys

import numpy as np
from safetensors.numpy import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "models/tiny")
rng = np.random.default_rng(1)
H, V, LAT, I_E, I_S, E, K = 256, 512, 128, 64 * 3, 128 * 2, 16, 4
cfg = dict(json.load(open(os.path.join(ROOT, "models/nemotron-nvfp4/config.json")))["llm_config"])
cfg.update(hidden_size=H, vocab_size=V, moe_latent_size=LAT, moe_intermediate_size=I_E, intermediate_size=I_E,
           moe_shared_expert_intermediate_size=I_S, n_routed_experts=E, num_experts_per_tok=K,
           mamba_num_heads=8, mamba_head_dim=16, n_groups=2, ssm_state_size=32, num_attention_heads=4,
           num_key_value_heads=2, head_dim=64, layers_block_type=["mamba", "moe", "attention", "moe", "mamba"])


def bf16(a):
    u = np.asarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


T = {}
def put_bf16(k, a): T[k] = bf16(a)
def put_fp8(k, shape):
    T[k + ".weight"] = rng.integers(0, 0x7F, shape, dtype=np.uint8) | (rng.integers(0, 2, shape, dtype=np.uint8) << 7)
    T[k + ".weight"][T[k + ".weight"] & 0x7F == 0x7F] = 0x30
    T[k + ".weight_scale"] = np.array(0.02 / np.sqrt(shape[1]), np.float32)
    T[k + ".input_scale"] = np.array([1.0], np.float32)
def put_fp4(k, n, kk):
    T[k + ".weight"] = rng.integers(0, 256, (n, kk // 2), dtype=np.uint8)
    T[k + ".weight_scale"] = rng.integers(0x28, 0x40, (n, kk // 16), dtype=np.uint8)
    T[k + ".weight_scale_2"] = np.array(rng.uniform(0.5, 2) / np.sqrt(kk) / 40, np.float32)
    T[k + ".input_scale"] = np.array(1.0, np.float32)


P = "language_model.backbone."
put_bf16(P + "embeddings.weight", rng.normal(0, 1, (V, H)))
put_bf16(P + "norm_f.weight", rng.uniform(0.5, 1.5, H))
put_fp8("language_model.lm_head", (V, H))
Im = cfg["mamba_num_heads"] * cfg["mamba_head_dim"]; GN = cfg["n_groups"] * cfg["ssm_state_size"]
for L, ty in enumerate(cfg["layers_block_type"]):
    m = f"{P}layers.{L}.mixer."
    put_bf16(f"{P}layers.{L}.norm.weight", rng.uniform(0.5, 1.5, H))
    if ty == "mamba":
        nh = cfg["mamba_num_heads"]
        put_fp8(m + "in_proj", (2 * Im + 2 * GN + nh, H)); put_fp8(m + "out_proj", (H, Im))
        put_bf16(m + "conv1d.weight", rng.normal(0, .5, (Im + 2 * GN, 1, 4)))
        put_bf16(m + "conv1d.bias", rng.normal(0, .1, Im + 2 * GN))
        put_bf16(m + "A_log", np.log(rng.uniform(1, 16, nh))); put_bf16(m + "D", rng.uniform(0.5, 1.5, nh))
        put_bf16(m + "dt_bias", rng.normal(-3, 1, nh)); put_bf16(m + "norm.weight", rng.uniform(0.5, 1.5, Im))
    elif ty == "attention":
        hd = cfg["head_dim"]
        put_fp8(m + "q_proj", (cfg["num_attention_heads"] * hd, H)); put_fp8(m + "o_proj", (H, cfg["num_attention_heads"] * hd))
        put_fp8(m + "k_proj", (cfg["num_key_value_heads"] * hd, H)); put_fp8(m + "v_proj", (cfg["num_key_value_heads"] * hd, H))
    else:
        put_bf16(m + "gate.weight", rng.normal(0, 1 / np.sqrt(H), (E, H)))
        T[m + "gate.e_score_correction_bias"] = rng.normal(0, 0.1, E).astype(np.float32)
        put_bf16(m + "fc1_latent_proj.weight", rng.normal(0, 1 / np.sqrt(H), (LAT, H)))
        put_bf16(m + "fc2_latent_proj.weight", rng.normal(0, 1 / np.sqrt(LAT), (H, LAT)))
        for e in range(E):
            put_fp4(f"{m}experts.{e}.up_proj", I_E, LAT); put_fp4(f"{m}experts.{e}.down_proj", LAT, I_E)
        put_fp4(m + "shared_experts.up_proj", I_S, H); put_fp4(m + "shared_experts.down_proj", H, I_S)

os.makedirs(D, exist_ok=True)
save_file(T, os.path.join(D, "model-00001-of-00001.safetensors"))
# safetensors.numpy writes uint16 as U16 and uint8 as U8; patch header dtypes to the checkpoint's BF16/F8_E4M3
f = os.path.join(D, "model-00001-of-00001.safetensors")
b = bytearray(open(f, "rb").read()); n = int.from_bytes(b[:8], "little"); h = json.loads(b[8:8 + n])
for k, v in h.items():
    if k == "__metadata__": continue
    if v["dtype"] == "U16": v["dtype"] = "BF16"
    if v["dtype"] == "U8" and (k.endswith("proj.weight") and "experts" not in k or k.endswith("weight_scale") and v["shape"] and len(v["shape"]) == 2 or "lm_head.weight" in k):
        v["dtype"] = "F8_E4M3"
hs = json.dumps(h).encode(); hs += b" " * (-len(hs) % 8)
open(f, "wb").write(len(hs).to_bytes(8, "little") + hs + b[8 + n:])
json.dump({"llm_config": cfg}, open(os.path.join(D, "config.json"), "w"))
print("wrote", D)

ids = "5,17,300,42,9,77,128,3"
env = dict(os.environ, NEMO_MODEL=D)
py = sys.executable
r1 = subprocess.run([py, os.path.join(ROOT, "ref/np_ref.py"), "--ids", ids, "--out", "/tmp/tiny_np.npz"], env=env, check=True)
r2 = subprocess.run([py, "-c", f"""
import sys; sys.path.insert(0, '{ROOT}/ref')
import numpy as np, mlx.core as mx, mlx_nemotron as M
m = M.build('bf16', '{D}')
l, _ = M.forward_all(m, [{ids}])
n = np.load('/tmp/tiny_np.npz')['logits']
d = np.abs(l - n).max(); print('max|mlx-np| logits', d, 'scale', np.abs(n).max(), 'top1 agree', (l.argmax(-1)==n.argmax(-1)).mean())
"""], env=env, check=True)
