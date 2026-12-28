#!/bin/bash
# Vision tower parity against the FP32 numpy golden (HF semantics): rel-L2 must be <= 1e-3.
set -eu
M="${MOCA_QWEN_DIR:-$HOME/Library/Application Support/actual/models}"
D=$(mktemp -d "${TMPDIR:?}/q38g.XXXXXX")
trap 'trash "$D"' EXIT
Q38_DUMP_RGB="$D/rgb" ./qrun "$M" Q4_K_M vision "$D/moca" "$1"
uv run -q --no-project --with gguf --with numpy python vgold.py "$M/mmproj-qwen3.8-27b-BF16.gguf" "$D/rgb" "$D/gold" "$D/moca"
