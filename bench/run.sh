#!/bin/bash
# Decode/prefill benchmark. usage: bench/run.sh <mlx-bf16|mlx-q8|m5|llamacpp> [--n N] [--prompt-len P]
# Prints one JSON line (CONTRACT.md §5) and appends it to bench/results.jsonl.
# Roofline uses ref/bytes_per_token.py and the bandwidth recorded in ROOFLINE.md (override BW_CPU/BW_GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
eng=${1:?engine}; shift
N=128; PL=128; extra=()
while [ $# -gt 0 ]; do case $1 in --n) N=$2; shift 2;; --prompt-len) PL=$2; shift 2;; *) extra+=("$1"); shift;; esac; done
BW_CPU=${BW_CPU:-265.8}; BW_GPU=${BW_GPU:-587.3}
PY=ref/.venv/bin/python
case $eng in
  mlx-bf16|mlx-q8) line=$($PY ref/mlx_nemotron.py bench --fp8 "${eng#mlx-}" --n "$N" --prompt-len "$PL" | tail -1);;
  m5) line=$(engine/m5 --model models/nemotron-nvfp4 --bench --n "$N" --prompt-len "$PL" "${extra[@]}" | tail -1);;
  llamacpp) line=$($PY bench/llamacpp_bench.py --n "$N" --prompt-len "$PL" "${extra[@]}" | tail -1);;
  *) echo "unknown engine $eng" >&2; exit 2;;
esac
bpt=$($PY ref/bytes_per_token.py $((PL + N)) | tail -1)
$PY - "$line" "$bpt" "$BW_CPU" "$BW_GPU" "$(git rev-parse --short HEAD)" <<'EOF' | tee -a bench/results.jsonl
import json, sys, time
r = json.loads(sys.argv[1]); b = json.loads(sys.argv[2]); cpu, gpu = float(sys.argv[3]), float(sys.argv[4])
bpt = b["bytes_per_token"]; d = r["decode_tok_s"]
r.update(bytes_per_token=bpt, roofline_cpu_tok_s=cpu * 1e9 / bpt, roofline_gpu_tok_s=gpu * 1e9 / bpt,
         pct_roofline_cpu=100 * d / (cpu * 1e9 / bpt), pct_roofline_gpu=100 * d / (gpu * 1e9 / bpt),
         commit=sys.argv[5], date=time.strftime("%Y-%m-%dT%H:%M:%S"))
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}))
EOF
