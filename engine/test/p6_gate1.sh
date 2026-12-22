#!/bin/bash
# Gate on a subset of golden prompts for env variants: p6_gate1.sh "<prompts>" "ENV=.." ...
cd "$(dirname "$0")/../.."; ps=$1; shift
export NM5_BACKEND=metal NM5_METALLIB=metal/build/nm5.metallib
for cfg in "$@"; do out=eval/cand/p6tmp; trash $out 2>/dev/null; mkdir -p $out
  for p in $ps; do ref/.venv/bin/python -c "import numpy as np,sys; print(' '.join(map(str,np.load(sys.argv[1])['ids'])))" eval/golden/$p.npz > $out/$p.ids
    env $cfg engine/m5 --model models/packed --prompt-ids $out/$p.ids --dump-prompt-logits $out/$p.f32 2>>$out/log; done
  echo "== $cfg"; ref/.venv/bin/python eval/run.py check --cand $out 2>&1 | grep -E '"name"|aggregate' | grep -oE '"(kl_mean|kl_max|top1_agree|name)": [^,}]*' | paste - - - - ; done
