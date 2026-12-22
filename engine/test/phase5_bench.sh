#!/bin/bash
# Phase 5 table: vision (1280x800), prefill 1k/3k, greedy + spec decode, union A/B. Run under bench/gpulock.sh.
cd "$(dirname "$0")/../.."
export NM5_BACKEND=metal NM5_METALLIB=${NM5_METALLIB:-metal/build/nm5.metallib}
echo "== vision 1280x800 (best of 3) vs CPU tower rows"
engine/build/visbench models/packed cua-eval/out/vp_app_1280.f32 800 1280 cua-eval/out/vp_app_1280.emb.f32 3 2>/dev/null
for L in 1024 3072; do
  best=0; for r in 1 2 3; do
    v=$(engine/m5 --model models/packed --bench --n 2 --prompt-len $L --eos -1 2>/dev/null | tail -1 | grep -o '"prefill_tok_s":[0-9.]*' | cut -d: -f2)
    best=$(echo "$best $v" | awk '{print ($2>$1)?$2:$1}'); done
  echo "== prefill L=$L best of 3: $best tok/s"
done
echo "== greedy (chat prompts, best of 3)"; engine/test/specbench.sh 3
echo "== spec k=3, sparse union T<=3 (default)"; engine/test/specbench.sh 3 --spec
echo "== spec k=3, phase-4 MoE (union T<=2, dense)"; NM5_MOE_UNION=2 NM5_UNION_DENSE=1 engine/test/specbench.sh 3 --spec
