"""Vision parity: engine vision tower (CPU, C) vs the checkpoint's own modeling code (modeling_radio.RadioModel +
NemotronH_Omni_Reasoning_V3VisionProjector) in PyTorch fp32 on CPU, real bf16 weights, same preprocessed pixels.

uv run python vision_parity.py <img1> [<img2> ...]   -> out/vision_parity.json
"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from common import CUA, MODEL_SRC, PACKED, VIS, preprocess

PKG = CUA / "build/nvpkg"


def load_reference():
    if not PKG.exists():
        PKG.mkdir(parents=True)
        for f in MODEL_SRC.glob("*.py"): shutil.copy(f, PKG / f.name)
        (PKG / "__init__.py").write_text("")
    sys.path.insert(0, str(PKG.parent))
    from transformers import AutoConfig
    from nvpkg.configuration_nemotron_h_omni import NemotronH_Omni_Reasoning_V3_Config
    from nvpkg.modeling_radio import RadioModel
    from nvpkg.modeling_nemotron_h_omni import NemotronH_Omni_Reasoning_V3VisionProjector
    cfg = NemotronH_Omni_Reasoning_V3_Config.from_pretrained(str(MODEL_SRC))
    vm = RadioModel(cfg.vision_config); vm.make_preprocessor_external()
    proj = NemotronH_Omni_Reasoning_V3VisionProjector(cfg)
    vsd, psd = {}, {}
    idx = json.load(open(MODEL_SRC / "model.safetensors.index.json"))["weight_map"]
    shards = sorted({v for k, v in idx.items() if not k.startswith("language_model")})
    for sh in shards:
        with safe_open(str(MODEL_SRC / sh), "pt") as f:
            for k in f.keys():
                if k.startswith("vision_model."): vsd[k[len("vision_model."):]] = f.get_tensor(k).float()
                elif k.startswith("vision_projector."): psd[k[len("vision_projector."):]] = f.get_tensor(k).float()
                elif k.startswith("mlp1."):
                    psd[{"mlp1.0.weight": "mlp1.norm.weight", "mlp1.1.weight": "mlp1.linear1.weight",
                         "mlp1.3.weight": "mlp1.linear2.weight"}[k]] = f.get_tensor(k).float()
    # modeling_radio.register_radio_conversion_mapping, applied by hand (we load sub-modules directly)
    ren = [("radio_model.model.patch_generator.video_embedder", "embeddings.video_patch_projection"),
           ("radio_model.model.patch_generator.embedder", "embeddings.patch_projection"),
           ("radio_model.model.patch_generator.pos_embed", "embeddings.position_embedding"),
           ("radio_model.model.patch_generator.cls_token.token", "embeddings.cls_register_token"),
           ("radio_model.model.blocks", "encoder.layer"), ("attn.proj", "attention.output.dense"),
           ("radio_model.input_conditioner", "input_conditioner"), ("radio_model.summary_idxs", "summary_idxs")]
    sd = {}
    for k, v in vsd.items():
        for a, b in ren: k = k.replace(a, b)
        if "attn.qkv" in k:
            for part, name in zip(v.chunk(3, 0), ("query", "key", "value")):
                sd[k.replace("attn.qkv", f"attention.attention.{name}")] = part
        else:
            sd[k] = v
    for n, p in vm.named_parameters():
        if "layer_scale" in n: sd[n] = torch.ones_like(p)   # layerscale_value 1.0, absent from checkpoint
    sd = {k: v for k, v in sd.items() if v.dtype.is_floating_point}
    mv, uv = vm.load_state_dict(sd, strict=False)
    assert not [k for k in mv if "summary_idxs" not in k and "input_conditioner" not in k], mv
    mp, up = proj.load_state_dict(psd, strict=False)
    print("vision missing:", [k for k in mv if "layer_scale" not in k][:10], "unexpected:", uv[:10], file=sys.stderr)
    print("proj missing:", mp, "unexpected:", up, file=sys.stderr)
    vm.float().eval(); proj.float().eval(); vm.config.torch_dtype = torch.float32
    return vm, proj, cfg


def main():
    imgs = sys.argv[1:]
    vm, proj, cfg = load_reference()
    mean = torch.tensor(cfg.norm_mean).view(1, 3, 1, 1); std = torch.tensor(cfg.norm_std).view(1, 3, 1, 1)
    res = []
    for p in imgs:
        img = Image.open(p)
        pix, ntok = preprocess(img)
        H, W = pix.shape[1:]
        pf = CUA / f"out/vp_{Path(p).stem}.f32"; ef = CUA / f"out/vp_{Path(p).stem}.emb.f32"
        pix.tofile(pf)
        mf = ef.with_suffix(".json")
        if not (os.environ.get("REUSE") and mf.exists()):
            r = subprocess.run([str(VIS), str(PACKED), str(pf), str(H), str(W), str(ef)], capture_output=True, text=True)
            if r.returncode: raise SystemExit(r.stderr)
            mf.write_text(r.stdout.strip().splitlines()[-1])
        eng_meta = json.loads(mf.read_text())
        eng = np.fromfile(ef, np.float32).reshape(eng_meta["rows"], -1)
        t0 = time.time()
        with torch.no_grad():
            pv = (torch.from_numpy(pix)[None] - mean) / std
            ref = proj(pv, vm)[0].numpy()
        ref_s = time.time() - t0
        d = eng - ref
        cos = (eng * ref).sum(1) / (np.linalg.norm(eng, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
        out = dict(image=str(p), orig_wh=[img.width, img.height], resized_hw=[H, W], image_tokens=ntok,
                   rows_engine=int(eng.shape[0]), rows_ref=int(ref.shape[0]),
                   rel_l2=float(np.linalg.norm(d) / np.linalg.norm(ref)), max_abs=float(np.abs(d).max()),
                   ref_absmax=float(np.abs(ref).max()), cos_min=float(cos.min()), cos_mean=float(cos.mean()),
                   engine_vision_s=eng_meta["vision_s"], engine_threads=eng_meta["threads"], ref_torch_fp32_cpu_s=ref_s,
                   torch_threads=torch.get_num_threads())
        print(json.dumps(out)); res.append(out)
    json.dump(res, open(CUA / "out/vision_parity.json", "w"), indent=1)


if __name__ == "__main__":
    main()
