"""libtoks_img (engine/tok.c, Nemotron-VL TARGET_PATCHES family) vs the checkpoint's HF image processor.

Reference = NemotronH_Omni_Reasoning_V3ImageProcessor._preprocess's arithmetic (PIL decode -> uint8 -> float32 torch
bicubic antialias interpolate -> (t/255 - mean)/std), via common.preprocess (bit-identical resize) plus the same
normalize. Compares the normalized CHW tensors and times decode+resize(+normalize) for both paths (best of N, one
image at a time, as the agent loop does). Writes results/toks_img_parity.json.
  uv run python toks_img_parity.py [--n-ss 120] [--reps 5]
"""
import argparse, glob, json, random, subprocess, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import CUA, MODEL_SRC, PP, ROOT, preprocess

TC = ROOT / "engine/build/tokcheck"
MEAN = torch.tensor(PP["norm_mean"]).view(1, 3, 1, 1); STD = torch.tensor(PP["norm_std"]).view(1, 3, 1, 1)


def hf_ref(path):
    pix, ntok = preprocess(Image.open(path))        # [3,H,W] = interpolate(...)/255 as float32 (processor order)
    t = torch.from_numpy(pix)[None]
    return ((t - MEAN) / STD)[0].numpy(), ntok


def hf_time(path, reps):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter(); hf_ref(path); best = min(best, time.perf_counter() - t0)
    return best * 1e3


def toks_raw(path):
    out = CUA / "out/toks/img.f32"
    r = subprocess.run([str(TC), "img", str(MODEL_SRC), str(path), str(out)], capture_output=True, text=True, check=True)
    H, W = map(int, r.stdout.split()[:2]); return np.fromfile(out, np.float32).reshape(3, H, W)


def toks(path, reps=1):
    out = CUA / "out/toks/img.f32"
    r = subprocess.run([str(TC), "img", str(MODEL_SRC), str(path), str(out), str(reps)], capture_output=True, text=True, check=True)
    H, W, nt, ms, normed = r.stdout.split(); H, W = int(H), int(W)
    x = np.fromfile(out, np.float32).reshape(3, H, W)
    if normed == "0":   # toks returned x/255 (it does not read norm_mean/norm_std); the engine normalizes, compare that way
        x = ((torch.from_numpy(x)[None] - MEAN) / STD)[0].numpy()
    return x, int(nt), float(ms)


def vision_parity(paths):
    """Engine vision rows from the PNG (libtoks_img in m5) vs from the Python-preprocessed f32 (old path)."""
    import os
    from common import PACKED, gpu_lock
    env = dict(os.environ, NM5_BACKEND="metal", NM5_METALLIB=str(ROOT / "metal/build/nm5.metallib")); m5 = str(ROOT / "engine/m5"); wd = CUA / "out/toks"; out = []
    with gpu_lock("T toks vision parity"):
        for p in paths:
            pix, _ = preprocess(Image.open(p)); pf = wd / "vp.f32"; pix.tofile(pf)
            a, b = wd / "vp_py.emb", wd / "vp_toks.emb"
            r1 = subprocess.run([m5, "--model", str(PACKED), "--ids", "1", "--image", str(pf), "--image-hw", f"{pix.shape[1]}x{pix.shape[2]}",
                                 "--dump-vision", str(a)], env=env, capture_output=True, text=True)
            r2 = subprocess.run([m5, "--model", str(PACKED), "--ids", "1", "--image", str(p), "--dump-vision", str(b)], env=env, capture_output=True, text=True)
            if r1.returncode or r2.returncode: raise RuntimeError(r1.stderr[-800:] + r2.stderr[-800:])
            ea, eb = np.fromfile(a, np.float32), np.fromfile(b, np.float32)
            out.append(dict(img=str(Path(p).relative_to(CUA)), rows=len(eb) // 4096 if len(eb) % 4096 == 0 else len(eb), same_len=len(ea) == len(eb),
                            rel_l2=float(np.linalg.norm(ea - eb) / np.linalg.norm(ea)) if len(ea) == len(eb) else None,
                            py_log=r1.stderr.strip().splitlines()[-1], toks_log=r2.stderr.strip().splitlines()[-1]))
            print(out[-1], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-ss", type=int, default=120); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--vision", type=int, default=0, help="also compare engine vision rows on the first N images (GPU)")
    a = ap.parse_args()
    imgs = [CUA / "out/app_1280.png", CUA / "out/app_2304x1440.png"]
    pool = sorted(glob.glob(str(CUA / "data/screenspot-v2/screenspotv2_image/*.png"))) + sorted(glob.glob(str(CUA / "data/screenspot-pro/images/*/*.png")))
    imgs += [Path(p) for p in random.Random(0).sample(pool, a.n_ss)]
    rows = []
    for p in imgs:
        ref, rn = hf_ref(p); got, tn, _ = toks(p)
        same_shape = ref.shape == got.shape and rn == tn
        d = np.abs(ref - got) if same_shape else None
        with Image.open(p) as im: src = im.size
        raw_ref = preprocess(Image.open(p))[0]; raw = toks_raw(p)
        rd = np.abs(raw_ref - raw) if raw.shape == raw_ref.shape else None
        rows.append(dict(raw_exact_frac=float((rd == 0).mean()) if rd is not None else 0.0,
                         raw_max_abs=float(rd.max()) if rd is not None else None, img=str(p.relative_to(CUA)), src_wh=src, hw=list(got.shape[1:]), tokens=tn, same_geometry=same_shape,
                         exact_frac=float((d == 0).mean()) if same_shape else 0.0, max_abs=float(d.max()) if same_shape else None,
                         rel_l2=float(np.linalg.norm(ref - got) / np.linalg.norm(ref)) if same_shape else None))
    lat = []
    for p in imgs[:2] + [Path(r["img"]) if Path(r["img"]).is_absolute() else CUA / r["img"] for r in rows[2:] if r["hw"] != list(Image.open(CUA / r["img"]).size[::-1])][:2]:
        _, _, tms = toks(p, a.reps)
        with Image.open(p) as im: src = im.size
        lat.append(dict(img=str(p.relative_to(CUA)), src_wh=src, toks_ms=tms, python_ms=hf_time(p, a.reps)))
    res = dict(n=len(rows), all_same_geometry=all(r["same_geometry"] for r in rows),
               n_bit_exact=sum(r["exact_frac"] == 1.0 for r in rows),
               n_raw_bit_exact=sum(r["raw_exact_frac"] == 1.0 for r in rows), worst_raw_max_abs=max(r["raw_max_abs"] or 0 for r in rows),
               min_raw_exact_frac=min(r["raw_exact_frac"] for r in rows), worst_max_abs=max(r["max_abs"] or 0 for r in rows),
               worst_rel_l2=max(r["rel_l2"] or 0 for r in rows), n_resized=sum(r["hw"] != [r["src_wh"][1], r["src_wh"][0]] for r in rows),
               latency=lat, rows=rows)
    if a.vision: res["vision"] = vision_parity(imgs[: a.vision])
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    json.dump(res, open(CUA / "results/toks_img_parity.json", "w"), indent=1)


if __name__ == "__main__":
    main()
