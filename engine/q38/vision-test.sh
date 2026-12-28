#!/bin/bash
set -eu
M="${MOCA_QWEN_DIR:-$HOME/Library/Application Support/actual/models}"
D=$(mktemp -d "${TMPDIR:?}/q38.XXXXXX")
trap 'trash "$D"' EXIT
./qrun "$M" Q4_K_M vision "$D/result" "$1"
"$2" "$M"/qwen3.8-27b-Q4_K_M-00001-of-00002.gguf "$M/mmproj-qwen3.8-27b-BF16.gguf" "$1" "$D/result" 2>"$D/ref.log"
