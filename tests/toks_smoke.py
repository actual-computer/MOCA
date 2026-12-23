#!/usr/bin/env python3
"""toks parity smoke: render + encode the 8 gate prompts natively (engine/build/tokcheck) and compare with the ids
the accuracy gate stores (tests/golden/eval_prompt_ids.json, from HF apply_chat_template + tokenizers).
Needs the checkpoint's tokenizer.json: $NM5_HF_DIR or $NEMOTRON_METAL_MODELS/nemotron-nvfp4 (default models/).
Exit 0 pass, 1 mismatch, 77 skipped (no tokenizer)."""
import json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hf = os.environ.get("NM5_HF_DIR") or os.path.join(os.environ.get("NEMOTRON_METAL_MODELS", os.path.join(ROOT, "models")), "nemotron-nvfp4")
if not os.path.exists(os.path.join(hf, "tokenizer.json")):
    print(f"toks smoke: SKIP (no tokenizer.json in {hf})"); sys.exit(77)
tc = os.path.join(ROOT, "engine", "build", "tokcheck")
blocks = [b.strip() for b in open(os.path.join(ROOT, "eval/prompts.txt"), encoding="utf-8").read().split("\n---\n") if b.strip()]
gold = json.load(open(os.path.join(ROOT, "tests/golden/eval_prompt_ids.json")))["ids"]
with tempfile.TemporaryDirectory() as d:
    rec, rend, txt, ids = (os.path.join(d, x) for x in ("rec", "rend", "txt", "ids"))
    open(rec, "wb").write(b"".join(b"\0" + p.encode() + b"\0" + b"0t\0" for p in blocks))
    subprocess.run([tc, "chat", hf, rec, rend], check=True)
    rendered = open(rend, "rb").read().split(b"\0")[: len(blocks)]
    open(txt, "wb").write(b"".join(r + b"\0" for r in rendered))
    subprocess.run([tc, "enc", hf, txt, ids], check=True, stderr=subprocess.DEVNULL)
    got = [[int(x) for x in l.split()] for l in open(ids).read().splitlines()]
bad = [i for i, (a, b) in enumerate(zip(got, gold)) if a != b] + list(range(min(len(got), len(gold)), max(len(got), len(gold))))
print(f"toks smoke: {len(gold) - len(bad)}/{len(gold)} gate prompts id-identical" + (f", mismatch: {bad}" if bad else ""))
sys.exit(1 if bad else 0)
