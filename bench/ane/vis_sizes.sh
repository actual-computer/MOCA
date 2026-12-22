#!/bin/bash
# GPU (engine Metal) vision tower at the ScreenSpot sizes used for the ANE comparison. Run under bench/gpulock.sh.
cd "$(dirname "$0")/../.."
E=cua-eval/out/emb_cache
NM5_BACKEND=metal engine/build/visbench models/packed bench/ane/ss/desktop_84.pix.f32 544 960 $E/178a36e14fff45fb_544x960_mps.f32 5 2>/dev/null | tail -1
NM5_BACKEND=metal engine/build/visbench models/packed bench/ane/ss/web_380.pix.f32 1088 1920 $E/f0aeb063a36d2e0c_1088x1920_mps.f32 3 2>/dev/null | tail -1
