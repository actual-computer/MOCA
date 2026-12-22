#!/bin/bash
# Phase 4 spec-decode check: greedy vs MTP k=2 vs k=3 on the chat prompts (tokens + tok/s + accepted drafts).
# usage: bench/spec3.sh [prompts...]  (run under bench/gpulock.sh)
cd "$(dirname "$0")/.."
P=${*:-01 03 05 07}
for p in $P; do
  for v in greedy k2 k3; do
    case $v in greedy) A="";; k2) A="--spec";; k3) A="--spec"; export NM5_K=3;; esac
    [ $v = k2 ] && export NM5_K=2; [ $v = greedy ] && unset NM5_K
    out=$(NM5_DBG=1 NM5_BACKEND=metal engine/m5 --model models/packed --prompt-ids eval/cand/metal3/p$p.ids --n 128 --eos -1 --bench $A 2>/tmp/spec3.err)
    ids=$(echo "$out" | grep -v '^{' | tr -d '\n' | md5 | cut -c1-8)
    j=$(echo "$out" | grep '^{')
    echo "p$p $v ids=$ids tok_s=$(echo $j | sed 's/.*"decode_tok_s":\([0-9.]*\).*/\1/') steps=$(echo $j | sed 's/.*"decode_forward_calls":\([0-9]*\).*/\1/') acc=$(echo $j | sed 's/.*"draft_accepted":\([0-9]*\).*/\1/') $(grep 'GPU' /tmp/spec3.err | sed 's/metal decode: //')"
  done
done
unset NM5_K
