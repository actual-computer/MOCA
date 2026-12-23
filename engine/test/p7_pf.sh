#!/bin/bash
# P: prefill A/B on the 1280x800 screenshot prompt (native path), NM5_PPROF per-part GPU sums + prefill tok/s.
# usage: bench/gpulock.sh engine/test/p7_pf.sh "ENV=.." "ENV=.." ...   (P7_REPS, default 2)
cd "$(dirname "$0")/../.."
export NM5_BACKEND=metal NM5_METALLIB=${NM5_METALLIB:-metal/build/nm5.metallib}
M5=${M5:-engine/m5}; IMG=${P7_IMG:-cua-eval/out/app_1280.png}
for i in $(seq ${P7_REPS:-2}); do for c in "$@"; do
  r=$(env $c NM5_PPROF=${P7_PPROF:-1} $M5 --model models/packed --image $IMG --prompt 'Task: "Export CSV"' --n 1 --eos 11 --bench 2>&1 |
      grep -oE '"prefill_tok_s":[0-9.]+|pprof (mamba|moe|attn) +[0-9]+ layers +[0-9.]+' | sed 's/  */ /g' | tr '\n' ' ')
  echo "[$c] $r"; done; done
