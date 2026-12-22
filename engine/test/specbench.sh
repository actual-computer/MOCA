#!/bin/bash
# Spec/greedy decode on the chat prompts, best of N, under one hold of the GPU lock.
# usage: engine/test/specbench.sh [N] [extra m5 args]   (prints prompt, decode tok/s, accepted drafts)
cd "$(dirname "$0")/../.."
N=${1:-3}; shift
export NM5_BACKEND=metal NM5_METALLIB=${NM5_METALLIB:-metal/build/nm5.metallib}
for p in p01 p03 p05 p07; do
  best=0; acc=; fb=
  for r in $(seq 1 "$N"); do
    out=$(NM5_DBG=1 engine/m5 --model models/packed --prompt-ids eval/cand/metal3/$p.ids --n 128 --eos -1 --bench "$@" 2>&1)
    d=$(echo "$out" | grep -o '"decode_tok_s":[0-9.]*' | cut -d: -f2); acc=$(echo "$out" | grep -o '"draft_accepted":[0-9]*' | cut -d: -f2)
    echo "$out" | grep -q fallback && fb=fallback
    best=$(echo "$best $d" | awk '{print ($2>$1)?$2:$1}')
  done
  echo "$p best_decode_tok_s=$best accepted=$acc $fb"
done
