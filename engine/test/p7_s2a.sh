#!/bin/bash
# P: screenshot -> action, 1280x800 native path (m5 --image png --prompt), old prefill (NM5_PF_ATTN=0 NM5_SSM_CH=0)
# vs current defaults, interleaved, with gpuwho before/after. usage: bench/gpulock.sh engine/test/p7_s2a.sh [reps]
cd "$(dirname "$0")/../.."
export NM5_BACKEND=metal NM5_METALLIB=${NM5_METALLIB:-metal/build/nm5.metallib}
M5=${M5:-engine/m5}
P=$'Task: "Export CSV"\nOutput the click position for this task as (x, y).'
python3 engine/test/gpuwho.py 2 1 2>&1 | tail -1
for i in $(seq ${1:-3}); do
  for c in "NM5_PF_ATTN=0 NM5_SSM_CH=0" "X=1"; do
    r=$(env $c $M5 --model models/packed --image cua-eval/out/app_1280.png --prompt "$P" --n 64 --eos 11 --spec --bench 2>&1 |
        grep -oE '"(vision_s|prefill_s|prefill_tok_s|prompt_tokens|gen_tokens|e2e_s|img_prep_s)":[0-9.]+' | tr '\n' ' ')
    echo "[$c] $r"
  done
done
python3 engine/test/gpuwho.py 2 1 2>&1 | tail -1
