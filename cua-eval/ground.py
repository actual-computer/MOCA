"""GUI-grounding benchmark (ScreenSpot-Pro / ScreenSpot-v2): click-in-bbox accuracy.

Pipeline per item: image -> card preprocessing (dynamic res, <=13312 patches) -> vision rows -> chat template
(non-thinking) -> LM greedy -> parse "(x, y)" -> map 0..1000 normalized coords to pixels -> hit if inside bbox.

  python ground.py subset --set pro|v2 --per-stratum K            -> out/subset_<set>.json (deterministic)
  python ground.py run --set pro --lm engine|mlx --vision ref|engine [--limit N]   -> out/ground_<set>_<lm>_<vision>.jsonl
  python ground.py score out/ground_*.jsonl

--vision ref    : checkpoint's own RADIO+projector in PyTorch fp32 on MPS (parity with the engine tower: rel L2 ~9e-6)
--vision engine : the engine's C vision tower (build/vis_dump, CPU), cached per image
--lm engine     : our engine LM on Metal (build/m5vl, snapshot of HEAD)
--lm mlx        : A's MLX reference (ref/mlx_nemotron.py, q8) - run via mlx_ref.py, not here
"""
import argparse, collections, hashlib, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

from common import CUA, PACKED, VIS, chat_prompt, decode, encode_with_image, gpu_lock, preprocess, run_m5vl

DATA = CUA / "data"
PROMPT = 'Task: "{instr}"\nOutput the click position for this task as (x, y).'


def load_set(name):
    items = []
    if name == "pro":
        for f in sorted((DATA / "screenspot-pro/annotations").glob("*.json")):
            for a in json.load(open(f)):
                x1, y1, x2, y2 = a["bbox"]
                items.append(dict(id=a["id"], img=str(DATA / "screenspot-pro/images" / a["img_filename"]),
                                  instr=a["instruction"], bbox=[x1, y1, x2, y2], stratum=f"{a['group']}/{a['ui_type']}",
                                  group=a["group"], ui_type=a["ui_type"], platform=a["platform"]))
    else:
        for plat in ("desktop", "mobile", "web"):
            for i, a in enumerate(json.load(open(DATA / f"screenspot-v2/screenspot_{plat}_v2.json"))):
                x, y, w, h = a["bbox"]
                items.append(dict(id=f"{plat}_{i}", img=str(DATA / "screenspot-v2/screenspotv2_image" / a["img_filename"]),
                                  instr=a["instruction"], bbox=[x, y, x + w, y + h], stratum=f"{plat}/{a['data_type']}",
                                  group=plat, ui_type=a["data_type"], platform=a["data_source"]))
    return items


def subset(name, k):
    by = collections.defaultdict(list)
    for it in load_set(name):
        if Path(it["img"]).exists(): by[it["stratum"]].append(it)
    out = []
    for s in sorted(by):   # deterministic: order by sha1(id) within each stratum
        out += sorted(by[s], key=lambda it: hashlib.sha1(it["id"].encode()).hexdigest())[:k]
    return out


NUM = re.compile(r"-?\d+(?:\.\d+)?")
PAIR = re.compile(r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\)\]]")


def parse_point(text):
    """First two numbers of the answer (after any </think>). Returns (x, y) or None."""
    t = text.split("</think>")[-1]
    pairs = PAIR.findall(t)
    if pairs: return (float(pairs[-1][0]), float(pairs[-1][1]))   # last explicit (x, y) / [x, y] pair
    m = NUM.findall(t)
    return (float(m[0]), float(m[1])) if len(m) >= 2 else None


def score_item(it, pt, W, H):
    x1, y1, x2, y2 = it["bbox"]
    if pt is None: return dict(hit_norm1000=False, hit_abs=False, px=None)
    px = (pt[0] / 1000 * W, pt[1] / 1000 * H)
    return dict(px=px, hit_norm1000=bool(x1 <= px[0] <= x2 and y1 <= px[1] <= y2),
                hit_abs=bool(x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2))


def engine_vision(pix):
    key = hashlib.sha1(pix.tobytes()).hexdigest()[:16] + f"_{pix.shape[1]}x{pix.shape[2]}_engine"
    d = CUA / "out/emb_cache"; d.mkdir(parents=True, exist_ok=True)
    p, mf = d / f"{key}.f32", d / f"{key}.json"
    if not p.exists():
        pf = CUA / f"out/tmp/vis_{key}.f32"; pf.parent.mkdir(parents=True, exist_ok=True); pix.tofile(pf)
        r = subprocess.run([str(VIS), str(PACKED), str(pf), str(pix.shape[1]), str(pix.shape[2]), str(p)],
                           capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr)
        mf.write_text(r.stdout.strip().splitlines()[-1]); pf.unlink()
    return p, json.loads(mf.read_text())["vision_s"]


def run(args):
    items = json.load(open(CUA / f"out/subset_{args.set}.json"))
    if args.only_cached_engine:   # items whose engine-native vision rows already exist
        pass
    if args.limit: items = items[: args.limit]
    out = CUA / f"out/ground_{args.set}_{args.lm}_{args.vision}.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    rv = None
    if args.vision == "ref":
        from ref_vision import RefVision
    for i, it in enumerate(items):
        if it["id"] in done: continue
        img = Image.open(it["img"]); W, H = img.size
        pix, ntok = preprocess(img)
        text = chat_prompt([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(instr=it["instr"])}]}])
        ids = encode_with_image(text, ntok)
        vis_s = None
        if args.vision == "engine":
            emb, vis_s = engine_vision(pix)          # CPU only, no GPU lock needed
        with gpu_lock(f"cua-eval ground {args.set} {it['id']}") as waited:
            if args.vision == "ref":
                if rv is None: rv = RefVision("mps")
                t0 = time.time(); emb = rv.embed(pix); vis_s = time.time() - t0
            gen, bench = run_m5vl(ids, emb, n_new=args.max_new)
        ans = decode(gen)
        pt = parse_point(ans)
        rec = dict(id=it["id"], stratum=it["stratum"], instr=it["instr"], img=Path(it["img"]).name, W=W, H=H,
                   bbox=it["bbox"], resized=list(pix.shape[1:]), image_tokens=ntok, prompt_tokens=len(ids),
                   answer=ans, point=pt, **score_item(it, pt, W, H), vision=args.vision, vision_s=vis_s,
                   lm_wall_s=bench["wall_s"], prefill_tok_s=bench.get("prefill_tok_s"), gpu_wait_s=waited)
        with open(out, "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"[{i+1}/{len(items)}] {it['id']} hit={rec['hit_norm1000']} pt={pt} ans={ans[:60]!r} lm={bench['wall_s']:.1f}s", flush=True)


def score(paths):
    for p in paths:
        rs = [json.loads(l) for l in open(p)]
        by = collections.defaultdict(list)
        for r in rs: by[r["stratum"]].append(r)
        n = len(rs); h = sum(r["hit_norm1000"] for r in rs); ha = sum(r["hit_abs"] for r in rs)
        unp = sum(r["point"] is None for r in rs)
        print(f"{p}: n={n} acc(norm0-1000)={h}/{n}={100*h/max(n,1):.1f}%  acc(if absolute px)={100*ha/max(n,1):.1f}%  unparsed={unp}")
        for s in sorted(by):
            g = by[s]; print(f"   {s:22s} n={len(g):3d} acc={100*sum(r['hit_norm1000'] for r in g)/len(g):5.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["subset", "run", "score"])
    ap.add_argument("--set", default="pro", choices=["pro", "v2"])
    ap.add_argument("--per-stratum", type=int, default=17)
    ap.add_argument("--lm", default="engine", choices=["engine"])
    ap.add_argument("--vision", default="ref", choices=["ref", "engine"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--only-cached-engine", action="store_true")
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args()
    if a.cmd == "subset":
        s = subset(a.set, a.per_stratum)
        json.dump(s, open(CUA / f"out/subset_{a.set}.json", "w"), indent=0)
        print(len(s), collections.Counter(x["stratum"] for x in s))
    elif a.cmd == "run": run(a)
    else: score(a.paths)
