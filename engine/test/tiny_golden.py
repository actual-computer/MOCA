"""Tiny synthetic Nemotron-H VL checkpoint + golden outputs from HF transformers' own modeling code.

Weights are drawn directly in the shipped formats (NVFP4 experts, FP8 per-tensor mamba/attn/lm_head,
bf16 rest), packed with D's weights/convert.py, and the *dequantized* values are loaded into the HF
reference (fp32), so engine-vs-golden differences measure only engine arithmetic.

uv run --python 3.13 --with torch --with "transformers>=5" --with numpy engine/test/tiny_golden.py <outdir>
"""
import importlib.util, json, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("convert", os.path.join(ROOT, "weights/convert.py"))
cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1234)
torch.manual_seed(0)

H, V = 128, 256
BLOCKS = ["mamba", "moe", "attention", "moe", "mamba", "moe"]
llm = dict(architectures=["NemotronHForCausalLM"], model_type="nemotron_h", hidden_size=H, vocab_size=V,
           layers_block_type=BLOCKS, num_hidden_layers=len(BLOCKS), num_attention_heads=4, num_key_value_heads=2,
           head_dim=32, mamba_num_heads=8, mamba_head_dim=16, n_groups=2, ssm_state_size=16, conv_kernel=4,
           expand=1, chunk_size=8, n_routed_experts=8, num_experts_per_tok=3, n_group=1, topk_group=1,
           moe_intermediate_size=64, moe_latent_size=64, moe_shared_expert_intermediate_size=128, n_shared_experts=1,
           intermediate_size=64, routed_scaling_factor=2.5, norm_topk_prob=True, layer_norm_epsilon=1e-5,
           mlp_hidden_act="relu2", mamba_hidden_act="silu", use_conv_bias=True, use_bias=False, mamba_proj_bias=False,
           mlp_bias=False, attention_bias=False, time_step_limit=[0.0, float("inf")], residual_in_fp32=False,
           tie_word_embeddings=False, mtp_layers_block_type=["attention", "moe"], num_nextn_predict_layers=1,
           eos_token_id=2, bos_token_id=1, pad_token_id=0)
VC = dict(hidden_size=64, num_attention_heads=4, num_hidden_layers=2, max_img_size=256, patch_size=16, num_cls_tokens=3,
          num_registers=7, layer_norm_eps=1e-6, mlp_ratio=4.0, hidden_act="gelu", qkv_bias=True, use_swiglu_ffn=False,
          norm_mean=[0.48145466, 0.4578275, 0.40821073], norm_std=[0.26862954, 0.26130258, 0.27577711])
cfg = dict(architectures=["NemotronH_Omni_Reasoning_V3"], downsample_ratio=0.5, img_context_token_id=18,
           norm_mean=VC["norm_mean"], norm_std=VC["norm_std"], patch_size=16, projector_hidden_size=128,
           ps_version="v2", vit_hidden_size=64, llm_config=llm, vision_config=VC)
json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)

CK = {}   # checkpoint-named tensors for D's converter
SD = {}   # HF-named fp32 tensors
FP4 = cv.FP4_LUT


def bf16(a):
    u = np.asarray(a, np.float32).view(np.uint32)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return u, (u.astype(np.uint32) << 16).view(np.float32)


def put_bf16(name, a):
    u, f = bf16(a); CK[name] = (u, "BF16"); return torch.tensor(f)


def put_f32(name, a):
    a = np.asarray(a, np.float32); CK[name] = (a, "F32"); return torch.tensor(a)


def put_nvfp4(name, N, K, std):
    codes = rng.integers(0, 256, (N, K // 2), dtype=np.uint8)
    sc = rng.integers(0x28, 0x40, (N, K // 16), dtype=np.uint8)        # e4m3 ~0.25..1
    g2 = np.float32(std / 2.5)
    CK[name] = (codes, "U8"); b = name[:-7]
    CK[b + ".weight_scale"] = (sc, "F8_E4M3"); CK[b + ".weight_scale_2"] = (np.array([g2], np.float32), "F32")
    vals = np.stack([FP4[codes & 15], FP4[codes >> 4]], -1).reshape(N, K)
    return torch.tensor(vals * np.repeat(cv.e4m3_to_f32(sc), 16, 1) * g2)


E4M3_ALL = cv.e4m3_to_f32(np.arange(256, dtype=np.uint8))
def put_fp8(name, N, K, std):
    codes = rng.integers(0, 256, (N, K), dtype=np.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x30                      # no NaN
    codes = np.where((codes & 0x78) > 0x48, codes & 0xC7 | 0x40, codes).astype(np.uint8)  # |x| <= ~4
    s = np.float32(std / 2.0)
    CK[name] = (codes, "F8_E4M3"); CK[name[:-7] + ".weight_scale"] = (np.array(s, np.float32), "F32")
    return torch.tensor(E4M3_ALL[codes] * s)


def norm_w(n): return 1 + 0.1 * rng.standard_normal(n)


LP = "language_model."
SD["backbone.embeddings.weight"] = put_bf16(LP + "backbone.embeddings.weight", rng.standard_normal((V, H)))
SD["backbone.norm_f.weight"] = put_bf16(LP + "backbone.norm_f.weight", norm_w(H))
SD["lm_head.weight"] = put_fp8(LP + "lm_head.weight", V, H, H ** -0.5)
MH, MD, G, NS, KC = 8, 16, 2, 16, 4
MI = MH * MD; CD = MI + 2 * G * NS; E, I, LT, SH = 8, 64, 64, 128


def moe_layer(ck, hf):
    SD[hf + "gate.weight"] = put_f32(ck + "gate.weight", rng.standard_normal((E, H)) * H ** -0.5)
    SD[hf + "gate.e_score_correction_bias"] = put_f32(ck + "gate.e_score_correction_bias", 0.1 * rng.standard_normal(E))
    SD[hf + "fc1_latent_proj.weight"] = put_bf16(ck + "fc1_latent_proj.weight", rng.standard_normal((LT, H)) * H ** -0.5)
    SD[hf + "fc2_latent_proj.weight"] = put_bf16(ck + "fc2_latent_proj.weight", rng.standard_normal((H, LT)) * LT ** -0.5)
    ups = [put_nvfp4(f"{ck}experts.{e}.up_proj.weight", I, LT, LT ** -0.5) for e in range(E)]
    dns = [put_nvfp4(f"{ck}experts.{e}.down_proj.weight", LT, I, I ** -0.5) for e in range(E)]
    SD[hf + "experts.up_proj"] = torch.stack(ups); SD[hf + "experts.down_proj"] = torch.stack(dns)
    SD[hf + "shared_experts.up_proj.weight"] = put_nvfp4(ck + "shared_experts.up_proj.weight", SH, H, H ** -0.5)
    SD[hf + "shared_experts.down_proj.weight"] = put_nvfp4(ck + "shared_experts.down_proj.weight", H, SH, SH ** -0.5)


def attn_layer(ck, hf, quant):
    for p, (n, k) in dict(q_proj=(128, H), k_proj=(64, H), v_proj=(64, H), o_proj=(H, 128)).items():
        SD[f"{hf}{p}.weight"] = put_fp8(f"{ck}{p}.weight", n, k, k ** -0.5) if quant else \
            put_bf16(f"{ck}{p}.weight", rng.standard_normal((n, k)) * k ** -0.5)


for i, bt in enumerate(BLOCKS):
    ck, hf = f"{LP}backbone.layers.{i}.mixer.", f"backbone.layers.{i}.mixer."
    SD[f"backbone.layers.{i}.norm.weight"] = put_bf16(f"{LP}backbone.layers.{i}.norm.weight", norm_w(H))
    if bt == "mamba":
        SD[hf + "in_proj.weight"] = put_fp8(ck + "in_proj.weight", MI + CD + MH, H, H ** -0.5)
        SD[hf + "out_proj.weight"] = put_fp8(ck + "out_proj.weight", H, MI, MI ** -0.5)
        SD[hf + "conv1d.weight"] = put_bf16(ck + "conv1d.weight", 0.5 * rng.standard_normal((CD, 1, KC)))
        SD[hf + "conv1d.bias"] = put_bf16(ck + "conv1d.bias", 0.1 * rng.standard_normal(CD))
        SD[hf + "A_log"] = put_f32(ck + "A_log", np.log(rng.uniform(1, 8, MH)))
        SD[hf + "D"] = put_f32(ck + "D", rng.uniform(0.5, 1.5, MH))
        SD[hf + "dt_bias"] = put_f32(ck + "dt_bias", rng.uniform(-3, -1, MH))
        SD[hf + "norm.weight"] = put_bf16(ck + "norm.weight", norm_w(MI))
    elif bt == "attention": attn_layer(ck, hf, True)
    else: moe_layer(ck, hf)

# MTP (no HF reference; engine checks spec-decode == plain decode)
mp = LP + "mtp.layers."
put_bf16(mp + "0.eh_proj.weight", rng.standard_normal((H, 2 * H)) * (2 * H) ** -0.5)
put_bf16(mp + "0.enorm.weight", norm_w(H)); put_bf16(mp + "0.hnorm.weight", norm_w(H))
put_bf16(mp + "0.norm.weight", norm_w(H)); attn_layer(mp + "0.mixer.", "_mtp0.", False)
put_bf16(mp + "1.norm.weight", norm_w(H)); moe_layer(mp + "1.mixer.", "_mtp1.")
put_bf16(mp + "1.final_layernorm.weight", norm_w(H))

# ---------------- LLM golden ----------------
from transformers.models.nemotron_h import NemotronHConfig, NemotronHForCausalLM
hc = NemotronHConfig(**{k: v for k, v in llm.items() if k not in ("architectures", "model_type")})
model = NemotronHForCausalLM(hc).float().eval()
sd = {k.replace("backbone.", "model.").replace("model.norm_f", "model.norm_f"): v for k, v in SD.items() if not k.startswith("_mtp")}
missing, unexpected = model.load_state_dict(sd, strict=False)
assert not unexpected, unexpected
assert all(("rotary" in m) for m in missing), missing
prompt = [1] + list(rng.integers(3, V, 23))
with torch.no_grad():
    ids = torch.tensor([prompt])
    logits = model(ids).logits[0].float().numpy()
    gen = model.generate(ids, max_new_tokens=16, do_sample=False, eos_token_id=None)[0, len(prompt):].tolist()
np.asarray(prompt, np.int32).tofile(f"{out}/prompt.i32")
logits.astype(np.float32).tofile(f"{out}/golden_logits.f32")
np.asarray(gen, np.int32).tofile(f"{out}/golden_greedy.i32")

# ---------------- vision golden ----------------
from transformers.models.radio import RadioConfig, RadioModel
rc = RadioConfig(**{k: v for k, v in VC.items()}, video_temporal_patch_size=None)
vm = RadioModel(rc).float().eval()
C, P = 64, 16; NP = (256 // P) ** 2
vsd = {}
VP = "vision_model.radio_model.model."
vsd["embeddings.patch_projection.weight"] = put_bf16(VP + "patch_generator.embedder.weight", rng.standard_normal((C, 3 * P * P)) * (3 * P * P) ** -0.5)
vsd["embeddings.position_embedding"] = put_bf16(VP + "patch_generator.pos_embed", 0.5 * rng.standard_normal((1, NP, C)))
vsd["embeddings.cls_register_token"] = put_bf16(VP + "patch_generator.cls_token.token", rng.standard_normal((10, C)))
for l in range(2):
    b, hb = f"{VP}blocks.{l}.", f"encoder.layer.{l}."
    for n in ("norm1", "norm2"):
        vsd[hb + n + ".weight"] = put_bf16(b + n + ".weight", norm_w(C)); vsd[hb + n + ".bias"] = put_bf16(b + n + ".bias", 0.1 * rng.standard_normal(C))
    qkv = rng.standard_normal((3 * C, C)) * C ** -0.5; qb = 0.1 * rng.standard_normal(3 * C)
    tq = put_bf16(b + "attn.qkv.weight", qkv); tb = put_bf16(b + "attn.qkv.bias", qb)
    for j, p in enumerate("qkv"):
        vsd[f"{hb}attention.{p}_proj.weight"] = tq[j * C:(j + 1) * C]; vsd[f"{hb}attention.{p}_proj.bias"] = tb[j * C:(j + 1) * C]
    vsd[hb + "attention.o_proj.weight"] = put_bf16(b + "attn.proj.weight", rng.standard_normal((C, C)) * C ** -0.5)
    vsd[hb + "attention.o_proj.bias"] = put_bf16(b + "attn.proj.bias", 0.1 * rng.standard_normal(C))
    vsd[hb + "mlp.fc1.weight"] = put_bf16(b + "mlp.fc1.weight", rng.standard_normal((4 * C, C)) * C ** -0.5)
    vsd[hb + "mlp.fc1.bias"] = put_bf16(b + "mlp.fc1.bias", 0.1 * rng.standard_normal(4 * C))
    vsd[hb + "mlp.fc2.weight"] = put_bf16(b + "mlp.fc2.weight", rng.standard_normal((C, 4 * C)) * (4 * C) ** -0.5)
    vsd[hb + "mlp.fc2.bias"] = put_bf16(b + "mlp.fc2.bias", 0.1 * rng.standard_normal(C))
    vsd[hb + "layer_scale1.lambda1"] = torch.ones(C); vsd[hb + "layer_scale2.lambda1"] = torch.ones(C)
missing, unexpected = vm.load_state_dict(vsd, strict=False)
assert not unexpected, unexpected
fl_w = put_bf16("vision_projector.vision_final_layernorm.weight", norm_w(C)); fl_b = put_bf16("vision_projector.vision_final_layernorm.bias", 0.1 * rng.standard_normal(C))
pn = put_bf16("mlp1.0.weight", norm_w(4 * C))
l1 = put_bf16("mlp1.1.weight", rng.standard_normal((128, 4 * C)) * (4 * C) ** -0.5)
l2 = put_bf16("mlp1.3.weight", rng.standard_normal((H, 128)) * 128 ** -0.5)
Hp, Wp = 64, 96
pix = rng.uniform(0, 1, (3, Hp, Wp)).astype(np.float32)
pix.tofile(f"{out}/pixels.f32")
with torch.no_grad():
    feats = vm(torch.tensor(pix)[None]).features[0]
    feats = torch.nn.functional.layer_norm(feats, (C,), fl_w, fl_b, 1e-6)
    h, w = Hp // P, Wp // P
    x = feats.reshape(1, h, w, C)
    # pixel_shuffle (ps_version v2), copied from NemotronH_Omni_Reasoning_V3VisionProjector
    n, ww, hh, c = x.size()
    x = x.view(n, ww, hh // 2, c * 2).permute(0, 2, 1, 3).contiguous().view(n, hh // 2, ww // 2, c * 4).permute(0, 2, 1, 3)
    x = x.reshape(-1, 4 * C)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * pn
    emb = torch.relu(x @ l1.T) ** 2 @ l2.T
emb.numpy().astype(np.float32).tofile(f"{out}/golden_vision.f32")

import struct
sd_dir = f"{out}/hf"; os.makedirs(sd_dir, exist_ok=True)
hdr, off, blobs = {}, 0, []
for k in sorted(CK):
    a, dt = CK[k]; bb = np.ascontiguousarray(a).tobytes()
    hdr[k] = dict(dtype=dt, shape=list(np.shape(a)), data_offsets=[off, off + len(bb)]); off += len(bb); blobs.append(bb)
hj = json.dumps(hdr).encode()
with open(f"{sd_dir}/model-00001-of-00001.safetensors", "wb") as f: f.write(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))
cv.HDR_DIR = sd_dir + "/noheaders"
for f in ("model.bin", "model.bin.done"):
    if os.path.exists(f"{out}/{f}"): os.unlink(f"{out}/{f}")
ents, pending = cv.convert(sd_dir, f"{out}/model.bin"); assert pending == 0
print(f"wrote {out}: {len(ents)} tensors, prompt {len(prompt)} toks, greedy {gen}, vision {tuple(emb.shape)}")
