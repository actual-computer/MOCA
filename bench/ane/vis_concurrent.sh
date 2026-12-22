#!/bin/bash
# GPU vision tower (visbench) alone, then while the ANE runs the Core ML tower in a loop. Run under bench/gpulock.sh.
cd "$(dirname "$0")/../.."
V="engine/build/visbench models/packed cua-eval/out/vp_app_1280.f32 800 1280 cua-eval/out/vp_app_1280.emb.f32 5"
echo "== GPU alone"; NM5_BACKEND=metal NM5_DBG=1 $V 2>&1 | grep -iE "ms|rel"
bench/ane/.venv/bin/python ane/vit.py run 50 80 cua-eval/out/vp_app_1280.f32 --n 40 > /tmp/nm5_ane_loop.txt 2>&1 &
sleep 60   # model load+compile
echo "== GPU while ANE tower loops"; NM5_BACKEND=metal NM5_DBG=1 $V 2>&1 | grep -iE "ms|rel"
wait; echo "== ANE during"; grep -E "predict" /tmp/nm5_ane_loop.txt
