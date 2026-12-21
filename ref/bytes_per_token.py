"""Bytes of weights + state read per decoded token, from the real checkpoint header (ref/tensors.json).
usage: python3 ref/bytes_per_token.py [context_len=4096]
Counts every tensor a single-token decode step must read once:
  all non-expert LM weights (mamba, attention, MoE gate/latent/shared, norms, lm_head, 1 embedding row),
  top-k=22 routed experts per MoE layer (expected unique experts for batch=1 is exactly 22),
  Mamba SSM state (fp32, read+write) and conv state, FP8 KV cache for 8 attention layers.
Excludes vision tower, projector (prefill-only) and MTP head (only used for speculative drafting).
"""
import json, math, re, sys

ctx = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
t = json.load(open("ref/tensors.json"))
cfg = json.load(open("models/nemotron-nvfp4/config.json"))["llm_config"]
B = {"F8_E4M3": 1, "U8": 1, "BF16": 2, "F32": 4, "I64": 8}
K = cfg["num_experts_per_tok"]; E = cfg["n_routed_experts"]
cat = {}
def add(c, n): cat[c] = cat.get(c, 0) + n
for k, v in t.items():
    n = math.prod(v["shape"]) * B[v["dtype"]]
    if not k.startswith("language_model.") or ".mtp." in k:
        continue
    if k.endswith("embeddings.weight"):
        add("embedding row", v["shape"][1] * 2); continue
    if ".experts." in k:
        add("routed experts (top-%d of %d)" % (K, E), n * K / E); continue
    if "lm_head" in k: add("lm_head (FP8)", n); continue
    if "shared_experts" in k: add("MoE shared expert (NVFP4)", n); continue
    if re.search(r"(gate|latent_proj)", k): add("MoE gate+latent proj (BF16)", n); continue
    if re.search(r"(q_proj|k_proj|v_proj|o_proj)", k): add("attention qkvo (FP8)", n); continue
    if re.search(r"mixer\.(in_proj|out_proj)", k): add("mamba in/out proj (FP8)", n); continue
    add("norms/conv/misc", n)
nm = cfg["layers_block_type"].count("mamba"); na = cfg["layers_block_type"].count("attention")
H, P, N = cfg["mamba_num_heads"], cfg["mamba_head_dim"], cfg["ssm_state_size"]
add("mamba SSM state fp32 (r+w)", nm * H * P * N * 4 * 2)
conv_dim = H * P + 2 * cfg["n_groups"] * N
add("mamba conv state", nm * conv_dim * (cfg["conv_kernel"] - 1) * 2 * 2)
add("KV cache FP8 @ctx=%d" % ctx, na * 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * ctx)
tot = sum(cat.values())
for c, n in sorted(cat.items(), key=lambda x: -x[1]):
    print(f"{n/1e9:8.3f} GB  {100*n/tot:5.1f}%  {c}")
print(f"{tot/1e9:8.3f} GB  total bytes/token (decode, batch 1, ctx {ctx})")
print(json.dumps({"bytes_per_token": tot, "ctx": ctx}))
