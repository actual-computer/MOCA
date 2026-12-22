#!/bin/bash
# Phase 6 prefill bench: random 3353-token prompt vs real ScreenSpot screenshot prompts (vision + prefill), N reps per config.
# usage: p6_prefill.sh "ENV=.. ENV2=.." ...  (P6_REPS, P6_ITEMS, P6_RANDOM=0). Run under bench/gpulock.sh.
# Logs other GPU clients (gpuwho.py) to $R/gpuwho.log.
cd "$(dirname "$0")/../.."; R=engine/test/results/p6; N=${P6_REPS:-2}
export NM5_BACKEND=metal NM5_METALLIB=${NM5_METALLIB:-metal/build/nm5.metallib}
python3 engine/test/gpuwho.py 2 100000 >> $R/gpuwho.log 2>&1 & W=$!
hwof() { case $1 in desktop_187) echo 1632x2080;; mobile_472) echo 2720x1248;; desktop_6) echo 544x960;; esac; }
# prints vision_s, prefill tok/s and s, and (with NM5_DBG=1) the summed GPU ms of the prefill chunks
f() { awk '/^chunk [0-9]+ gpu/ { g += $4 } { while (match($0, /"(vision_s|prefill_tok_s|prefill_s)":[0-9.]+|pprof (mamba|moe|attn) .*/)) { printf "%s ", substr($0, RSTART, RLENGTH); $0 = substr($0, RSTART + RLENGTH) } }
  END { if (g) printf "chunk_gpu_ms:%.0f", g; print "" }'; }
for cfg in "${@:-X=1}"; do echo "== $cfg"
  [ "${P6_RANDOM:-1}" = 1 ] && for i in $(seq $N); do echo -n "random3353 "; env $cfg engine/m5 --model models/packed --bench --n 1 --prompt-len 3353 --eos -1 2>&1 | tee -a $R/p6_prefill.raw | f; done
  for it in ${P6_ITEMS:-desktop_187}; do hw=$(hwof $it)
    for i in $(seq $N); do echo -n "$it "; env $cfg engine/m5 --model models/packed --prompt-ids $R/$it.ids --image $R/$it.f32 --image-hw $hw --n 1 --eos 11 --bench 2>&1 | tee -a $R/p6_prefill.raw | f; done; done
done
kill $W
