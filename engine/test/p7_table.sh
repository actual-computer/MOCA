#!/bin/bash
# P: prefill tok/s, old prefill path (per-row attention, per-channel scan, 64-row MoE blocks) vs current defaults,
# random 3353 tokens and the 3353-token desktop_187 screenshot prompt. usage: bench/gpulock.sh engine/test/p7_table.sh [reps]
cd "$(dirname "$0")/../.."; R=engine/test/results/p6
export NM5_BACKEND=metal NM5_METALLIB=${NM5_METALLIB:-metal/build/nm5.metallib}; M5=${M5:-engine/m5}
OLD="NM5_PF_ATTN=0 NM5_SSM_CH=0 NM5_MOE_WL=64"
python3 engine/test/gpuwho.py 2 1 2>&1 | tail -1
for i in $(seq ${1:-3}); do for c in "$OLD" "X=1"; do
  a=$(env $c $M5 --model models/packed --bench --n 1 --prompt-len 3353 --eos -1 2>&1 | grep -oE '"prefill_tok_s":[0-9.]+')
  b=$(env $c $M5 --model models/packed --prompt-ids $R/desktop_187.ids --image $R/desktop_187.f32 --image-hw 1632x2080 --n 1 --eos 11 --bench 2>&1 |
      grep -oE '"(vision_s|prefill_tok_s)":[0-9.]+' | tr '\n' ' ')
  echo "[$c] random3353 $a | desktop_187 $b"; done; done
python3 engine/test/gpuwho.py 2 1 2>&1 | tail -1
