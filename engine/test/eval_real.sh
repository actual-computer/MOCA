#!/bin/bash
# Accuracy gate on real weights: dump all-position logits for each golden prompt (prompt + golden
# greedy continuation), then A's eval/run.py check. usage: engine/test/eval_real.sh <name> [m5 args...]
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?name}; shift
out=eval/cand/$name; mkdir -p "$out"
for f in eval/golden/p*.npz; do
  p=$(basename "$f" .npz)
  ref/.venv/bin/python -c "import numpy as np,sys; print(' '.join(map(str,np.load(sys.argv[1])['ids'])))" "$f" > "$out/$p.ids"
  engine/m5 --model "${M5_MODEL:-models/packed}" --prompt-ids "$out/$p.ids" --dump-prompt-logits "$out/$p.f32" "$@" 2>>"$out/log"
done
ref/.venv/bin/python eval/run.py check --cand "$out" | tee "$out/check.txt"
