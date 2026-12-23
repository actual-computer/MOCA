#!/usr/bin/env python3
"""Fail if any distinctive line of NVIDIA's reference Python appears in our tracked sources.
Reference lines: engine/ref_src/*.py plus the checkpoint's *.py / *.jinja ($NEMOTRON_METAL_MODELS/nemotron-nvfp4,
default models/nemotron-nvfp4) when present. Lines >= 45 chars, not comments/docstring markers/imports."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
hf = os.path.join(os.environ.get("NEMOTRON_METAL_MODELS", "models"), "nemotron-nvfp4")
refs = [f for f in files if f.startswith("engine/ref_src/") and f.endswith(".py")]
if os.path.isdir(hf): refs += [os.path.join(hf, f) for f in os.listdir(hf) if f.endswith((".py", ".jinja"))]
lines = {}
for f in refs:
    for l in open(f, errors="ignore"):
        s = l.strip()
        if len(s) >= 45 and not s.startswith(("#", '"""', "'''")) and "import" not in s: lines.setdefault(s, f)
hits = 0
for f in files:
    if f.startswith(("engine/ref_src/", "third_party/")) or not os.path.isfile(f) or os.path.getsize(f) > 3e6: continue
    t = open(f, errors="ignore").read()
    for s, src in lines.items():
        if s in t: hits += 1; print(f"{f}: line from {src}: {s[:100]}")
print(f"{len(lines)} reference lines from {len(refs)} files checked against {len(files)} tracked files: {hits} hits")
sys.exit(1 if hits else 0)
