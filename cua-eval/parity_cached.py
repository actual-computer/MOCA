"""Vision parity on ScreenSpot-v2 images whose engine-native rows were computed during the benchmark
(out/emb_cache/*_engine.f32): compare with the reference tower in PyTorch fp32 on CPU and on MPS."""
import hashlib, json, time
import numpy as np, torch
from PIL import Image
from common import CUA, preprocess
from vision_parity import load_reference
rows = [json.loads(l) for l in open(CUA / "out/ground_v2_engine_engine.jsonl")]
vm, proj, cfg = load_reference()
mean = torch.tensor(cfg.norm_mean).view(1, 3, 1, 1); std = torch.tensor(cfg.norm_std).view(1, 3, 1, 1)
res = []
for r in rows:
    pix, n = preprocess(Image.open(CUA / "data/screenspot-v2/screenspotv2_image" / r["img"]))
    key = hashlib.sha1(pix.tobytes()).hexdigest()[:16] + f"_{pix.shape[1]}x{pix.shape[2]}"
    eng = np.fromfile(CUA / f"out/emb_cache/{key}_engine.f32", np.float32).reshape(n, -1)
    mps = np.fromfile(CUA / f"out/emb_cache/{key}_mps.f32", np.float32).reshape(n, -1)
    t = time.time()
    with torch.no_grad(): ref = proj((torch.from_numpy(np.ascontiguousarray(pix))[None] - mean) / std, vm)[0].numpy()
    dt = time.time() - t
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    o = dict(id=r["id"], orig_wh=[r["W"], r["H"]], resized_hw=list(pix.shape[1:]), image_tokens=n,
             engine_vs_ref_cpu_rel_l2=rel(eng, ref), mps_vs_ref_cpu_rel_l2=rel(mps, ref), engine_vs_mps_rel_l2=rel(eng, mps),
             engine_vision_s=r["vision_s"], ref_cpu_fp32_s=dt)
    print(json.dumps(o)); res.append(o)
json.dump(res, open(CUA / "out/vision_parity_v2.json", "w"), indent=1)
