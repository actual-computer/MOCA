"""Screenshot -> action latency, 1280x800, old path (Python: PIL+torch resize, jinja, HF tokenizers, f32/ids files,
then m5 --prompt-ids --image f32) vs native path (m5 --image shot.png --prompt '...', toks inside the engine).
Interleaved A/B under the GPU lock; reports per-run Python-side prep, engine e2e (vision+prefill+decode, plus toks
prep for native) and process wall. usage (cua-eval/ env): uv run python ../engine/test/s2a_bench.py [--reps 5] [--spec]"""
import argparse, json, os, statistics as st, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cua-eval"))
from PIL import Image
from common import MODEL_SRC, PACKED, chat_prompt, encode_with_image, gpu_lock, preprocess, run_native
from ground import PROMPT

ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--spec", action="store_true")
ap.add_argument("--img", default=str(ROOT / "cua-eval/out/app_1280.png")); ap.add_argument("--instr", default="Export CSV")
a = ap.parse_args()
prompt = PROMPT.format(instr=a.instr); tmp = ROOT / "engine/test/results/tmp"; tmp.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, NM5_BACKEND="metal", NM5_METALLIB=str(ROOT / "metal/build/nm5.metallib"))
old, new = [], []
with gpu_lock("T s2a bench"):
    for r in range(a.reps):
        t0 = time.perf_counter()
        pix, ntok = preprocess(Image.open(a.img))
        ids = encode_with_image(chat_prompt([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]), ntok)
        pf, idf = tmp / "s2a.f32", tmp / "s2a.ids"; pix.tofile(pf); idf.write_text(" ".join(map(str, ids)))
        prep = time.perf_counter() - t0
        cmd = [str(ROOT / "engine/m5"), "--model", str(PACKED), "--prompt-ids", str(idf), "--image", str(pf), "--image-hw",
               f"{pix.shape[1]}x{pix.shape[2]}", "--n", "1024", "--eos", "11", "--bench"] + (["--spec"] if a.spec else [])
        t1 = time.perf_counter(); p = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True); w = time.perf_counter() - t1
        lines = [l for l in p.stdout.splitlines() if l.strip()]; b = json.loads(lines[1]); gen = lines[0].split()
        old.append(dict(py_prep_s=prep, e2e_s=b["e2e_s"], vision_s=b["vision_s"], prefill_s=b["prefill_s"], gen=len(gen), proc_wall_s=w, total_s=prep + w,
                        ids=gen))
        t1 = time.perf_counter(); ans, g, b = run_native(a.img, prompt, n_new=1024, spec=a.spec); w = time.perf_counter() - t1
        new.append(dict(img_prep_s=b["img_prep_s"], tok_s=b["tok_s"], e2e_s=b["e2e_s"], vision_s=b["vision_s"], prefill_s=b["prefill_s"],
                        gen=len(g), proc_wall_s=w, total_s=w, answer=ans, ids=[str(x) for x in g]))
        print(f"rep {r}: old prep {prep*1e3:.1f} ms e2e {old[-1]['e2e_s']:.3f} s | native prep {(b['img_prep_s']+b['tok_s'])*1e3:.1f} ms "
              f"e2e {b['e2e_s']:.3f} s | same ids {old[-1]['ids'] == new[-1]['ids']} | {ans!r}", flush=True)
summ = lambda xs, k: dict(median=st.median(x[k] for x in xs), min=min(x[k] for x in xs))
res = dict(img=a.img, spec=a.spec, reps=a.reps, same_ids_all=all(o["ids"] == n["ids"] for o, n in zip(old, new)),
           old={k: summ(old, k) for k in ("py_prep_s", "e2e_s", "vision_s", "prefill_s", "proc_wall_s", "total_s")},
           native={k: summ(new, k) for k in ("img_prep_s", "tok_s", "e2e_s", "vision_s", "prefill_s", "proc_wall_s", "total_s")},
           gen_tokens=[x["gen"] for x in new])
print(json.dumps(res, indent=1))
json.dump(res, open(ROOT / f"engine/test/results/s2a_toks{'_spec' if a.spec else ''}.json", "w"), indent=1)
