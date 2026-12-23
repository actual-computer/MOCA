#!/bin/bash
# D2 exact-rollback test (Mamba conv/SSM + KV after partial acceptance of a T=3 MTP verify). Exit 0 = PASS.
# usage: engine/test/rbtest.sh [prompt ids...]   (run under bench/gpulock.sh)
cd "$(dirname "$0")/../.."
P=${*:-01 03 05 07}; rc=0
for p in $P; do
  NM5_RBTEST=1 NM5_BACKEND=metal engine/m5 --model models/packed --prompt-ids eval/cand/metal3/p$p.ids --n 8 --eos -1 2>&1 | grep rbtest | sed "s/^/p$p /"
  [ ${PIPESTATUS[0]} = 0 ] || rc=1
done
exit $rc
