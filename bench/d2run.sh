#!/bin/bash
# usage: d2run.sh prompt [m5 args]
p=$1; shift
out=$(NM5_SYNC=1 NM5_DBG=1 NM5_BACKEND=metal engine/m5 --model models/packed --prompt-ids eval/cand/metal3/p$p.ids --n 128 --eos -1 --bench "$@" 2>/tmp/d2.err)
j=$(echo "$out" | grep '^{'); ids=$(echo "$out" | grep -v '^{' | tr -d '\n' | md5 | cut -c1-8)
echo "p$p $* ids=$ids tok_s=$(echo $j | sed 's/.*"decode_tok_s":\([0-9.]*\).*/\1/') acc=$(echo $j | sed 's/.*"draft_accepted":\([0-9]*\).*/\1/') | $(grep 'metal sync' /tmp/d2.err)"
