# ScreenSpot-v2 accuracy check with ANE (Core ML fp16) vision embeddings vs the fp32 reference tower, same LM binary
# (cua-eval's m5vl, Metal) and prompt flow as cua-eval/ground.py (ref arm = out/ground_v2_engine_ref[_redo].jsonl).
#   1. (cua-eval env)  uv run --project cua-eval python ane/ss_ane.py prep 510,2040     -> bench/ane/ss/<id>.{pix.f32,json}
#   2. (ane venv)      bench/ane/.venv/bin/python ane/ss_ane.py embed                  -> <id>.ane.f32 (+ rel L2 vs ref cache)
#   3. (cua-eval env)  uv run --project cua-eval python ane/ss_ane.py lm               -> bench/ane/ss/results.jsonl + summary
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SS = ROOT / "bench/ane/ss"; SS.mkdir(parents=True, exist_ok=True)
CUA = ROOT / "cua-eval"


def ref_arm():
    r = {}
    for f in ["ground_v2_engine_ref.jsonl", "ground_v2_engine_ref_redo.jsonl"]:   # redo (larger budget) overrides
        p = CUA / "out" / f
        if p.exists():
            for l in open(p): d = json.loads(l); r[d["id"]] = d
    return r


def prep(toks):
    sys.path.insert(0, str(CUA))
    from PIL import Image
    from common import chat_prompt, encode_with_image, preprocess
    from ground import PROMPT
    items = {it["id"]: it for it in json.load(open(CUA / "out/subset_v2.json"))}
    for id_, d in ref_arm().items():
        if d["image_tokens"] not in toks: continue
        it = items[id_]; img = Image.open(it["img"])
        pix, ntok = preprocess(img)
        text = chat_prompt([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(instr=it["instr"])}]}])
        key = hashlib.sha1(pix.tobytes()).hexdigest()[:16] + f"_{pix.shape[1]}x{pix.shape[2]}_mps"
        pix.tofile(SS / f"{id_}.pix.f32")
        json.dump(dict(id=id_, H=pix.shape[1], W=pix.shape[2], ntok=ntok, ids=encode_with_image(text, ntok),
                       ref_emb=str(CUA / "out/emb_cache" / f"{key}.f32")), open(SS / f"{id_}.json", "w"))
        print("prep", id_, pix.shape)


def embed():
    sys.path.insert(0, str(ROOT / "ane"))
    import coremltools as ct
    import vit
    st = vit.ST(); models = {}
    for mf in sorted(SS.glob("*.json")):
        if mf.name == "results.jsonl": continue
        m = json.load(open(mf)); out = SS / f"{m['id']}.ane.f32"
        if out.exists(): continue
        r, c = m["H"] // 16, m["W"] // 16
        if (r, c) not in models:
            name = f"vit_{r}x{c}_fp16_q512"
            if not (Path(vit.OUT) / f"{name}.mlpackage").exists(): vit.build(r, c)
            models[(r, c)] = ct.models.MLModel(str(Path(vit.OUT) / f"{name}.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
        pix = np.fromfile(SS / f"{m['id']}.pix.f32", np.float32).reshape(3, m["H"], m["W"])
        pt, x0 = vit.prep(st, pix, r, c)
        t = time.time()
        o = models[(r, c)].predict({"patches": pt[None, :, None, :].astype(np.float16), "x0": x0[None, :, None, :].astype(np.float16)})
        ms = (time.time() - t) * 1e3
        y = list(o.values())[0].astype(np.float32).reshape(4096, -1).T.copy()
        y.tofile(out)
        rl = None
        if os.path.exists(m["ref_emb"]):
            ref = np.fromfile(m["ref_emb"], np.float32).reshape(y.shape); rl = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
        m.update(ane_ms=ms, rel_l2_vs_ref=rl); json.dump(m, open(mf, "w"))
        print(f"embed {m['id']} {r}x{c} {ms:.0f} ms rel L2 vs ref {rl}")


def lm(max_new=160):
    sys.path.insert(0, str(CUA))
    from common import decode, gpu_lock, run_m5vl
    from ground import parse_point, score_item
    items = {it["id"]: it for it in json.load(open(CUA / "out/subset_v2.json"))}
    ref = ref_arm(); res = SS / "results.jsonl"
    done = {json.loads(l)["id"] for l in open(res)} if res.exists() else set()
    for mf in sorted(SS.glob("*.json")):
        m = json.load(open(mf))
        if m["id"] in done or not (SS / f"{m['id']}.ane.f32").exists(): continue
        it = items[m["id"]]; rd = ref[m["id"]]
        n = max_new if "_redo" not in str(rd.get("src", "")) else 1024
        with gpu_lock(f"ANE ss {m['id']}"):
            gen, bench = run_m5vl(m["ids"], SS / f"{m['id']}.ane.f32", n_new=max(n, len(rd.get("answer", "")) // 2 + 64))
        ans = decode(gen); pt = parse_point(ans); sc = score_item(it, pt, rd["W"], rd["H"])
        rec = dict(id=m["id"], tokens=m["ntok"], rel_l2=m.get("rel_l2_vs_ref"), ane_ms=m.get("ane_ms"), hit_ane=sc["hit_norm1000"],
                   hit_ref=rd["hit_norm1000"], pt_ane=pt, pt_ref=rd["point"])
        with open(res, "a") as f: f.write(json.dumps(rec) + "\n")
        print(rec, flush=True)
    summary()


def summary():
    rs = [json.loads(l) for l in open(SS / "results.jsonl")]
    a = sum(r["hit_ane"] for r in rs); b = sum(r["hit_ref"] for r in rs)
    flips = [(r["id"], r["hit_ref"], r["hit_ane"]) for r in rs if r["hit_ane"] != r["hit_ref"]]
    l2 = [r["rel_l2"] for r in rs if r["rel_l2"] is not None]
    print(f"n={len(rs)} ANE-vision hits {a} vs ref-vision hits {b}; flips {flips}; rel L2 vs ref median {np.median(l2) if l2 else None}")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "prep": prep({int(x) for x in sys.argv[2].split(",")})
    elif c == "embed": embed()
    elif c == "lm": lm()
    elif c == "summary": summary()
