#!/bin/bash
# Phase 6 vision sweep: 1280x800 (1000 rows, parity vs C tower) and 1440x2304 (3240 rows, parity vs fp32 Metal tower).
# usage: p6_vis.sh "ENV=.. ENV2=.." ...   (set P6_SMALL=0 / P6_BIG=0 to skip a size, P6_REPS)
cd "$(dirname "$0")/../.." ; V=engine/build/visbench; R=engine/test/results/p6; n=${P6_REPS:-3}
for cfg in "$@"; do
  echo "== $cfg"
  [ "${P6_SMALL:-1}" = 1 ] && env $cfg $V models/packed cua-eval/out/vp_app_1280.f32 800 1280 cua-eval/out/vp_app_1280.emb.f32 $n 2>&1 | grep -E '^\{|rror'
  [ "${P6_BIG:-1}" = 1 ] && env $cfg $V models/packed $R/big_1440x2304.f32 1440 2304 $R/big_ref_f32.emb $n 2>&1 | grep -E '^\{|rror'
done
