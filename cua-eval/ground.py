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
    if args.pick_per_stratum:     # first N per stratum (same deterministic order as the subset)
        seen = collections.Counter(); keep = []
        for it in items:
            if seen[it["stratum"]] < args.pick_per_stratum: keep.append(it); seen[it["stratum"]] += 1
        items = keep
    if args.limit: items = items[: args.limit]
    out = CUA / f"out/ground_{args.set}_{args.lm}_{args.vision}.jsonl"
    if args.redo_truncated:   # re-run answers cut off by the token budget (no <|im_end|>) with a larger budget
        trunc = {json.loads(l)["id"] for l in open(out) if "<|im_end|>" not in json.loads(l)["answer"]}
        items = [it for it in items if it["id"] in trunc]
        out = out.with_name(out.stem + "_redo.jsonl")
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


def pick(items, k):
    seen = collections.Counter(); keep = []
    for it in items:
        if seen[it["stratum"]] < k: keep.append(it); seen[it["stratum"]] += 1
    return keep


def mlx_jobs(args):
    """Jobs for mlx_ref.py: same prompt ids and the same cached reference vision rows the engine run used."""
    items = pick(json.load(open(CUA / f"out/subset_{args.set}.json")), args.pick_per_stratum)
    jobs = []
    for it in items:
        pix, ntok = preprocess(Image.open(it["img"]))
        key = hashlib.sha1(pix.tobytes()).hexdigest()[:16] + f"_{pix.shape[1]}x{pix.shape[2]}_mps"
        emb = CUA / "out/emb_cache" / f"{key}.f32"
        assert emb.exists(), f"no cached ref vision rows for {it['id']} (run the engine pass first)"
        text = chat_prompt([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(instr=it["instr"])}]}])
        jobs.append(dict(id=it["id"], ids=encode_with_image(text, ntok), emb=str(emb), n_new=args.max_new))
    p = CUA / f"out/mlx_jobs_{args.set}.json"; json.dump(jobs, open(p, "w")); print(p, len(jobs))


def mlx_score(args):
    """Score mlx_ref.py outputs and compare item-by-item with the engine run (same vision rows)."""
    items = {it["id"]: it for it in json.load(open(CUA / f"out/subset_{args.set}.json"))}
    eng = {json.loads(l)["id"]: json.loads(l) for l in open(CUA / f"out/ground_{args.set}_engine_ref.jsonl")}
    rp = CUA / f"out/ground_{args.set}_engine_ref_redo.jsonl"
    if rp.exists(): eng.update({json.loads(l)["id"]: json.loads(l) for l in open(rp)})
    rows = []
    for l in open(CUA / f"out/mlx_{args.set}.jsonl"):
        r = json.loads(l); it = items[r["id"]]; e = eng.get(r["id"])
        ans = decode(r["out_ids"]); pt = parse_point(ans)
        sc = score_item(it, pt, e["W"], e["H"]) if e else None
        rows.append(dict(id=r["id"], stratum=it["stratum"], mlx_answer=ans, mlx_point=pt, mlx_hit=sc["hit_norm1000"] if sc else None,
                         engine_answer=e["answer"] if e else None, engine_point=e["point"] if e else None,
                         engine_hit=e["hit_norm1000"] if e else None, mlx_wall_s=r["wall_s"]))
    both = [x for x in rows if x["engine_hit"] is not None]
    same_ans = sum(x["mlx_answer"].strip() == x["engine_answer"].strip() for x in both)
    dist = [max(abs(a - b) for a, b in zip(x["mlx_point"], x["engine_point"])) for x in both if x["mlx_point"] and x["engine_point"]]
    out = dict(set=args.set, n=len(both), mlx_acc=sum(x["mlx_hit"] for x in both) / max(len(both), 1),
               engine_acc_same_items=sum(x["engine_hit"] for x in both) / max(len(both), 1),
               identical_answer_text=same_ans, hit_agreement=sum(x["mlx_hit"] == x["engine_hit"] for x in both),
               point_max_coord_diff_median=sorted(dist)[len(dist) // 2] if dist else None,
               point_within_10_of_1000=sum(d <= 10 for d in dist), rows=rows)
    json.dump(out, open(CUA / f"out/parity_{args.set}.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k != "rows"})


def score(paths):
    for p in paths:
        rs = [json.loads(l) for l in open(p)]
        redo = Path(p).with_name(Path(p).stem + "_redo.jsonl")
        if redo.exists():   # answers truncated at the first budget, re-run with a larger one
            rd = {json.loads(l)["id"]: json.loads(l) for l in open(redo)}
            print(f"  merged {len(rd)} re-runs of budget-truncated answers from {redo.name}")
            rs = [rd.get(r["id"], r) for r in rs]
        trunc = sum("<|im_end|>" not in r["answer"] for r in rs)
        print(f"  answers still truncated: {trunc}")
        by = collections.defaultdict(list)
        for r in rs: by[r["stratum"]].append(r)
        n = len(rs); h = sum(r["hit_norm1000"] for r in rs); ha = sum(r["hit_abs"] for r in rs)
        unp = sum(r["point"] is None for r in rs)
        print(f"{p}: n={n} acc(norm0-1000)={h}/{n}={100*h/max(n,1):.1f}%  acc(if absolute px)={100*ha/max(n,1):.1f}%  unparsed={unp}")
        for s in sorted(by):
            g = by[s]; print(f"   {s:22s} n={len(g):3d} acc={100*sum(r['hit_norm1000'] for r in g)/len(g):5.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["subset", "run", "score", "mlx-jobs", "mlx-score"])
    ap.add_argument("--set", default="pro", choices=["pro", "v2"])
    ap.add_argument("--per-stratum", type=int, default=17)
    ap.add_argument("--lm", default="engine", choices=["engine"])
    ap.add_argument("--vision", default="ref", choices=["ref", "engine"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--pick-per-stratum", type=int, default=0)
    ap.add_argument("--redo-truncated", action="store_true")
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args()
    if a.cmd == "subset":
        s = subset(a.set, a.per_stratum)
        json.dump(s, open(CUA / f"out/subset_{a.set}.json", "w"), indent=0)
        print(len(s), collections.Counter(x["stratum"] for x in s))
    elif a.cmd == "run": run(a)
    elif a.cmd == "mlx-jobs": mlx_jobs(a)
    elif a.cmd == "mlx-score": mlx_score(a)
    else: score(a.paths)
