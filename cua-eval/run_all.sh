#!/bin/bash
# Sequential V workload (one GPU client at a time; each item takes /tmp/nm5-gpu.lock).
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY agent.py --vision ref > out/live_ref.log 2>&1
$PY ground.py run --set v2 > out/run_v2.log 2>&1
$PY ground.py run --set pro > out/run_pro.log 2>&1
echo ALLDONE >> out/run_pro.log
