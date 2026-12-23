#!/bin/bash
# Fresh-clone smoke test: clone (recursive) into a scratch dir, build with one `make`, run `make test`, and a
# one-prompt run against existing weights (no download). Catches partial commits that only build in a dirty tree.
#   scripts/fresh-clone-smoke.sh [repo-url-or-path] [ref]      (default: this checkout's origin, HEAD of main)
# Env: NEMOTRON_METAL_MODELS (default <this repo>/models), TINY (default <this repo>/engine/test/tiny), NO_RUN=1.
set -uo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
url="${1:-$(git -C "$here" remote get-url origin)}"; ref="${2:-main}"
dir="${TMPDIR:-/tmp}/nm-fresh-$$"
export NEMOTRON_METAL_MODELS="${NEMOTRON_METAL_MODELS:-$here/models}"
git clone -q --recursive --branch "$ref" "$url" "$dir" || { echo "clone failed" >&2; exit 1; }
cd "$dir" && echo "fresh clone at $(git log --oneline -1) in $dir"
make -j8 > build.log 2>&1 || { grep -m20 -B2 -A4 error build.log; echo "FAIL: make (log: $dir/build.log)"; exit 1; }
echo "ok: make"
make test TINY="${TINY:-$here/engine/test/tiny}" > test.log 2>&1 || { tail -30 test.log; echo "FAIL: make test"; exit 1; }
grep -E "ALL PASS|toks smoke|cli smoke|reference lines|rollback" test.log; echo "ok: make test"
if [ -z "${NO_RUN:-}" ] && [ -f "$NEMOTRON_METAL_MODELS/packed/model.bin" ]; then
  out=$("$here/bench/gpulock.sh" ./nemotron-metal run "What is the capital of France? One word." --n 16 2>/dev/null)
  echo "run: $out"; case "$out" in *Paris*) echo "ok: run";; *) echo "FAIL: run"; exit 1;; esac
fi
echo "PASS (scratch clone left at $dir; trash it when done)"
