"""toks (native C tokenizer, engine/tok.c) vs the Python path (HF tokenizers + jinja chat template).

Checks exact ID parity and latency on: eval/prompts.txt (vs the gate's stored ids), every ScreenSpot-v2 and
ScreenSpot-Pro grounding prompt (rendered chat text and ids, image tokens expanded), and a multilingual + code
corpus (encode ids, full decode and streaming decode). Writes results/toks_parity.json.
  uv run python toks_parity.py [--corpus DIR]
"""
import argparse, glob, json, os, random, statistics, subprocess, sys, time
from pathlib import Path

from common import CUA, MODEL_SRC, PP, ROOT, chat_prompt, target_patches, tokenizer
from ground import PROMPT

TC = ROOT / "engine/build/tokcheck"
WD = CUA / "out/toks"; WD.mkdir(parents=True, exist_ok=True)


def run(mode, recs_bytes, name):
    inp, out = WD / f"{name}.in", WD / f"{name}.out"
    inp.write_bytes(recs_bytes)
    r = subprocess.run([str(TC), mode, str(MODEL_SRC), str(inp), str(out)], capture_output=True, text=True, check=True)
    return out.read_bytes(), r.stderr


def toks_encode(texts, name):
    out, err = run("enc", b"\0".join(t.encode() for t in texts) + b"\0", name)
    ids = [[int(x) for x in l.split()] for l in out.decode().split("\n")[: len(texts)]]
    ms = float(err.split(" in ")[1].split(" ms")[0])
    return ids, ms


def hf_encode(texts):
    tok = tokenizer(); t = time.perf_counter()
    ids = [tok.encode(s, add_special_tokens=False).ids for s in texts]
    return ids, (time.perf_counter() - t) * 1e3


def cmp(a, b):
    bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return dict(n=len(a), mismatches=len(bad), first_bad=bad[:5])


def screenspot_items():
    from PIL import Image
    items = []
    v2 = CUA / "data/screenspot-v2"
    for f in sorted(v2.glob("screenspot_*_v2.json")):
        for it in json.load(open(f)):
            items.append((v2 / "screenspotv2_image" / it["img_filename"], it["instruction"]))
    pro = CUA / "data/screenspot-pro"
    for f in sorted(glob.glob(str(pro / "annotations/*.json"))):
        for it in json.load(open(f)):
            w, h = it["img_size"]; items.append(((w, h), it["instruction"]))
            if it.get("instruction_cn"): items.append(((w, h), it["instruction_cn"]))
    out = []
    for src, instr in items:
        if isinstance(src, tuple): w, h = src
        else:
            with Image.open(src) as im: w, h = im.size
        wp, hp = target_patches(w, h)
        out.append((instr, wp * hp // 4))
    return out


def jinja_with_image(system, user, ntok, think=False):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}] if ntok else user}]
    text = chat_prompt(msgs, enable_thinking=think)
    if ntok: text = text.replace("<image>", "<img>" + "<|placeholder|>" * ntok + "</img>", 1).replace("<|placeholder|>", "<image>")
    return text


def chat_parity(cases, name):
    rec = b"".join((c[0] or "").encode() + b"\0" + c[1].encode() + b"\0" + (str(c[2]) + ("t" if c[3:] and c[3] else "")).encode() + b"\0"
                   for c in cases)
    out, _ = run("chat", rec, name)
    native = [x.decode() for x in out.split(b"\0")[: len(cases)]]
    ref = [jinja_with_image(*c) for c in cases]
    return native, ref


def corpus(extra_dir):
    docs = []
    wk = Path(extra_dir or "") / "wiki.jsonl"
    if wk.exists():
        docs += [json.loads(l)["text"] for l in open(wk)]
    code = [p for pat in ("engine/*.c", "engine/*.h", "metal/*.metal", "metal/*.m", "kernels/*.S", "kernels/*.c", "**/*.py",
                          "third_party/toks/src/core/*.c")
            for p in glob.glob(str(ROOT / pat), recursive=True) if "/.venv/" not in p and "/build/" not in p]
    import sysconfig
    code += sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "*.py")))[:400]
    for p in sorted(set(code)):
        try: docs.append(Path(p).read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError): pass
    for t in ("data/tr.txt", "data/opus48.txt"):
        if (CUA / t).exists(): docs.append((CUA / t).read_text(encoding="utf-8", errors="strict"))
    docs = [d for d in docs if d and "\0" not in d]
    # plus 4 KiB windows at random char offsets (odd boundaries)
    rnd = random.Random(0); chunks = []
    for d in docs:
        for _ in range(2):
            if len(d) > 64: i = rnd.randrange(len(d) - 32); chunks.append(d[i:i + rnd.randrange(16, 4096)])
    return docs + chunks


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--corpus", default=os.path.expanduser("~/.hermes/cache/scratch/corp"))
    a = ap.parse_args(); res = {}

    # 1. eval prompts: native chat + encode vs the gate's stored ids (HF apply_chat_template)
    blocks = [b.strip() for b in (ROOT / "eval/prompts.txt").read_text().split("\n---\n") if b.strip()]
    nat, ref = chat_parity([(None, p, 0, True) for p in blocks], "evalchat")   # gate ids use enable_thinking default (True)
    ids, _ = toks_encode(nat, "evalenc")
    gold = [json.load(open(ROOT / f"eval/prompts/p{i:02d}.json")) for i in range(len(blocks))]
    res["eval_prompts"] = dict(chat_text=cmp(nat, ref), ids_vs_gate=cmp(ids, gold))

    # 2. ScreenSpot grounding prompts (v2 all + Pro all, Pro en + zh), rendered with image tokens
    ss = screenspot_items()
    cases = [(None, PROMPT.format(instr=i), n) for i, n in ss]
    from agent import SYSTEM
    cases += [(SYSTEM, f"Task: {i}\nNext action:", n) for i, n in ss[:300]]
    nat, ref = chat_parity(cases, "sschat")
    tids, tms = toks_encode(nat, "ssenc"); hids, hms = hf_encode(ref)
    t1 = time.perf_counter(); [jinja_with_image(*c) for c in cases]; jms = (time.perf_counter() - t1) * 1e3
    res["screenspot_prompts"] = dict(chat_text=cmp(nat, ref), ids=cmp(tids, hids), n_tokens=sum(map(len, hids)),
                                     toks_encode_ms=tms, hf_encode_ms=hms, jinja_render_ms=jms)

    # 3. corpus: encode, decode, stream decode
    docs = corpus(a.corpus)
    tids, tms = toks_encode(docs, "corpenc"); hids, hms = hf_encode(docs)
    nb = sum(len(d.encode()) for d in docs)
    res["corpus"] = dict(docs=len(docs), bytes=nb, ids=cmp(tids, hids), toks_encode_ms=tms, hf_encode_ms=hms,
                         toks_MBps=nb / tms / 1e3, hf_MBps=nb / hms / 1e3)
    (WD / "dec.in").write_text("\n".join(" ".join(map(str, x)) for x in hids if x) + "\n")
    subprocess.run([str(TC), "dec", str(MODEL_SRC), str(WD / "dec.in"), str(WD / "dec.out")], check=True)
    parts = (WD / "dec.out").read_bytes().split(b"\0")
    tok = tokenizer(); hd = [tok.decode(x, skip_special_tokens=False) for x in hids if x]
    full = [p.decode("utf-8", "replace") for p in parts[0::2][: len(hd)]]
    strm = [p.decode("utf-8", "replace") for p in parts[1::2][: len(hd)]]
    res["corpus"]["decode"] = cmp(full, hd); res["corpus"]["stream_decode"] = cmp(strm, hd)
    print(json.dumps(res, indent=1))
    json.dump(res, open(CUA / "results/toks_parity.json", "w"), indent=1)


if __name__ == "__main__":
    main()
