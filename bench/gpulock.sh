#!/bin/bash
# Run a command holding /tmp/nm5-gpu.lock (shared with other agents using the GPU). Waits if held.
L=/tmp/nm5-gpu.lock
while ! (set -o noclobber; echo "$$ $(date) phase4-G" > "$L") 2>/dev/null; do sleep 5; done
trap 'trash "$L" 2>/dev/null || /bin/rm -f "$L"' EXIT
util() { ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2; }
for i in $(seq 1 60); do u=$(util); [ "${u:-0}" -lt 10 ] && break; sleep 2; done
echo "gpulock: GPU utilization at start ${u}%" >&2
"$@"
