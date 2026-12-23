"""End-to-end ScreenSpot grounding with the engine's OWN vision tower (engine/m5 --image, Metal tower + LM in one
process). Reuses cua-eval's preprocessing, prompt, tokenizer and scoring (read-only import).
usage (from cua-eval/, its uv env): uv run python ../engine/test/screenspot_e2e.py [--set v2] [--max-new 1024] [--spec]
Writes engine/test/results/ss_<set>_e2e[_spec].jsonl (resumable) and prints accuracy + latency summary."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cua-eval"))
from PIL import Image
from common import chat_prompt, decode, encode_with_image, gpu_lock, preprocess
from ground import PROMPT, parse_point, score_item

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="v2"); ap.add_argument("--max-new", type=int, default=1024)
ap.add_argument("--spec", action="store_true"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--native", action="store_true", help="m5 --image <png> --prompt <text>: toks tokenizer/template/image prep in the engine")
a = ap.parse_args()
items = json.load(open(ROOT / f"cua-eval/out/subset_{a.set}.json"))[: a.limit or None]
out = ROOT / f"engine/test/results/ss_{a.set}_e2e{'_spec' if a.spec else ''}{'_native' if a.native else ''}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
tmp = ROOT / "engine/test/results/tmp"; tmp.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, NM5_BACKEND="metal", NM5_METALLIB=os.environ.get("M5_METALLIB", str(ROOT / "metal/build/nm5.metallib")))
for i, it in enumerate(items):
    if it["id"] in done: continue
    img = Image.open(it["img"]); W, H = img.size
    if a.native:   # no Python preprocessing/tokenization: PNG + prompt text straight into m5
        from common import run_native
        with gpu_lock(f"T e2e native screenspot {it['id']}") as waited:
            t0 = time.time(); ans, gen, bench = run_native(it["img"], PROMPT.format(instr=it["instr"]), n_new=a.max_new, spec=a.spec); wall = time.time() - t0
        pt = parse_point(ans)
        rec = dict(id=it["id"], stratum=it["stratum"], W=W, H=H, resized=bench["img_hw"], image_tokens=bench["image_tokens"], prompt_tokens=bench["prompt_tokens"],
                   gen_tokens=len(gen), answer=ans, point=pt, **score_item(it, pt, W, H), proc_wall_s=wall, gpu_wait_s=waited,
                   **{k: bench[k] for k in ("tok_s", "img_prep_s", "vision_s", "prefill_s", "prefill_tok_s", "decode_tok_s", "gen_s", "e2e_s", "draft_accepted", "load_s")})
        with open(out, "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"[{i+1}/{len(items)}] {it['id']} hit={rec['hit_norm1000']} prep={bench['img_prep_s']*1e3:.1f}ms tok={bench['tok_s']*1e3:.2f}ms "
              f"vis={bench['vision_s']:.2f}s prefill={bench['prefill_s']:.2f}s gen={len(gen)} e2e={bench['e2e_s']:.2f}s", flush=True)
        continue
    pix, ntok = preprocess(img)
    text = chat_prompt([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(instr=it["instr"])}]}])
    ids = encode_with_image(text, ntok)
    pf, idf = tmp / "pix.f32", tmp / "p.ids"; pix.tofile(pf); idf.write_text(" ".join(map(str, ids)))
    cmd = [os.environ.get("M5_BIN", str(ROOT / "engine/m5")), "--model", str(ROOT / "models/packed"), "--prompt-ids", str(idf), "--image", str(pf),
           "--image-hw", f"{pix.shape[1]}x{pix.shape[2]}", "--n", str(a.max_new), "--eos", "11", "--bench"] + (["--spec"] if a.spec else [])
    with gpu_lock(f"G e2e screenspot {it['id']}") as waited:
        t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, env=env); wall = time.time() - t0
    if r.returncode: raise RuntimeError(r.stderr[-2000:])
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    gen = [int(x) for x in lines[0].split()]; bench = json.loads(lines[1])
    ans = decode(gen); pt = parse_point(ans)
    rec = dict(id=it["id"], stratum=it["stratum"], W=W, H=H, resized=list(pix.shape[1:]), image_tokens=ntok, prompt_tokens=len(ids),
               gen_tokens=len(gen), answer=ans, point=pt, **score_item(it, pt, W, H), proc_wall_s=wall, gpu_wait_s=waited,
               **{k: bench[k] for k in ("vision_s", "prefill_s", "prefill_tok_s", "decode_tok_s", "gen_s", "e2e_s", "draft_accepted", "load_s")})
    with open(out, "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"[{i+1}/{len(items)}] {it['id']} hit={rec['hit_norm1000']} vis={bench['vision_s']:.2f}s prefill={bench['prefill_s']:.2f}s "
          f"({bench['prefill_tok_s']:.0f} tok/s) gen={len(gen)} e2e={bench['e2e_s']:.2f}s", flush=True)
recs = [json.loads(l) for l in open(out)]
import statistics as st
n = len(recs); acc = sum(r["hit_norm1000"] for r in recs) / n
print(json.dumps(dict(n=n, acc=round(acc, 4), median_vision_s=st.median(r["vision_s"] for r in recs),
      median_prefill_s=st.median(r["prefill_s"] for r in recs), median_e2e_s=st.median(r["e2e_s"] for r in recs),
      median_image_tokens=st.median(r["image_tokens"] for r in recs), median_gen_tokens=st.median(r["gen_tokens"] for r in recs),
      truncated=sum("<|im_end|>" not in r["answer"] and r["gen_tokens"] >= a.max_new for r in recs))))
