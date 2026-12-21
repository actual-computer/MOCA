"""Full-size synthetic checkpoint for speed benchmarking (real per-layer shapes, fewer layers).

Random weights in the shipped formats; values are meaningless, shapes/bytes are exact, so per-layer
decode time measured on it extrapolates to the 88-layer model (engine reports per-type timings).
uv run --python 3.13 --with numpy engine/test/make_synth.py engine/test/full [pattern]
"""
import importlib.util, json, os, struct, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("convert", os.path.join(ROOT, "weights/convert.py"))
cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)
out = sys.argv[1]; os.makedirs(out + "/hf", exist_ok=True)
pattern = (sys.argv[2] if len(sys.argv) > 2 else "mamba,moe,attention,moe").split(",")
real = json.load(open(os.path.join(ROOT, "engine/config.json")))
cfg = dict(real); llm = dict(real["llm_config"]); llm["layers_block_type"] = pattern; llm["num_hidden_layers"] = len(pattern)
cfg["llm_config"] = llm; json.dump(cfg, open(out + "/config.json", "w"), indent=1)
rng = np.random.default_rng(0)
H, V = llm["hidden_size"], llm["vocab_size"]; E, I, LT = llm["n_routed_experts"], llm["moe_intermediate_size"], llm["moe_latent_size"]
SH = llm["moe_shared_expert_intermediate_size"]; MH, MD, G, NS = llm["mamba_num_heads"], llm["mamba_head_dim"], llm["n_groups"], llm["ssm_state_size"]
MI = MH * MD; CD = MI + 2 * G * NS; NQ, NKV, HD = llm["num_attention_heads"], llm["num_key_value_heads"], llm["head_dim"]

shard = 0; T = {}
def flush():
    global shard, T
    if not T: return
    hdr, off, blobs = {}, 0, []
    for k in sorted(T):
        dt, a = T[k]; bb = np.ascontiguousarray(a).tobytes(); hdr[k] = dict(dtype=dt, shape=list(np.shape(a)), data_offsets=[off, off + len(bb)]); off += len(bb); blobs.append(bb)
    hj = json.dumps(hdr).encode()
    with open(f"{out}/hf/model-{shard:05d}.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj)
        for b in blobs: f.write(b)
    shard += 1; T = {}

def bf16(name, shape, std):
    a = (rng.standard_normal(shape, dtype=np.float32) * std).view(np.uint32) >> 16; T[name] = ("BF16", a.astype(np.uint16))
def f32(name, a): T[name] = ("F32", np.asarray(a, np.float32))
def nvfp4(name, N, K, std):
    T[name] = ("U8", rng.integers(0, 256, (N, K // 2), dtype=np.uint8)); b = name[:-7]
    T[b + ".weight_scale"] = ("F8_E4M3", rng.integers(0x28, 0x40, (N, K // 16), dtype=np.uint8))
    T[b + ".weight_scale_2"] = ("F32", np.array(std / 2.5, np.float32))
def fp8(name, N, K, std):
    c = rng.integers(0, 256, (N, K), dtype=np.uint8); c = np.where((c & 0x78) > 0x48, c & 0xC7 | 0x40, c).astype(np.uint8)
    T[name] = ("F8_E4M3", c); T[name[:-7] + ".weight_scale"] = ("F32", np.array(std / 2, np.float32))

LP = "language_model."
bf16(LP + "backbone.embeddings.weight", (V, H), 1.0); bf16(LP + "backbone.norm_f.weight", (H,), 0.0)
T[LP + "backbone.norm_f.weight"] = ("BF16", np.full(H, 0x3F80, np.uint16))
fp8(LP + "lm_head.weight", V, H, H ** -0.5); flush()
for i, bt in enumerate(pattern):
    p = f"{LP}backbone.layers.{i}."; T[p + "norm.weight"] = ("BF16", np.full(H, 0x3F80, np.uint16)); p += "mixer."
    if bt == "mamba":
        fp8(p + "in_proj.weight", MI + CD + MH, H, H ** -0.5); fp8(p + "out_proj.weight", H, MI, MI ** -0.5)
        bf16(p + "conv1d.weight", (CD, 1, 4), 0.5); bf16(p + "conv1d.bias", (CD,), 0.1)
        f32(p + "A_log", np.log(rng.uniform(1, 8, MH))); f32(p + "D", np.ones(MH)); f32(p + "dt_bias", rng.uniform(-3, -1, MH))
        T[p + "norm.weight"] = ("BF16", np.full(MI, 0x3F80, np.uint16))
    elif bt == "attention":
        for n, (N, K) in dict(q_proj=(NQ * HD, H), k_proj=(NKV * HD, H), v_proj=(NKV * HD, H), o_proj=(H, NQ * HD)).items(): fp8(f"{p}{n}.weight", N, K, K ** -0.5)
    else:
        bf16(p + "gate.weight", (E, H), H ** -0.5); f32(p + "gate.e_score_correction_bias", np.zeros(E))
        bf16(p + "fc1_latent_proj.weight", (LT, H), H ** -0.5); bf16(p + "fc2_latent_proj.weight", (H, LT), LT ** -0.5)
        nvfp4(p + "shared_experts.up_proj.weight", SH, H, H ** -0.5); nvfp4(p + "shared_experts.down_proj.weight", H, SH, SH ** -0.5)
        for e in range(E):
            nvfp4(f"{p}experts.{e}.up_proj.weight", I, LT, LT ** -0.5); nvfp4(f"{p}experts.{e}.down_proj.weight", LT, I, I ** -0.5)
    flush()
cv.HDR_DIR = out + "/hf/noheaders"
ents, pending = cv.convert(out + "/hf", out + "/model.bin"); assert pending == 0
print("pattern", pattern)
