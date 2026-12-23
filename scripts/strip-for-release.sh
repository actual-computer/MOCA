#!/bin/bash
# Make a release copy with NVIDIA's reference files removed from ALL history. Never touches this checkout or main:
# it clones into a NEW directory, rewrites history there with git filter-repo, and leaves pushing to you.
#
#   scripts/strip-for-release.sh <dest-dir> [--drop-config] [--branch main]
#
# Removed paths (every commit): engine/ref_src/ (NVIDIA/HF Apache-2.0 modeling code + checkpoint metadata JSONs).
# --drop-config also removes engine/config.json (NVIDIA model config; only engine/test/make_synth.py reads it).
# After: review, run `make && make test` in <dest-dir>, then push to a NEW remote (e.g. the Actual org repo).
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
dest="${1:?usage: strip-for-release.sh <dest-dir> [--drop-config] [--branch B]}"; shift
branch=main; drop_cfg=0
while [ $# -gt 0 ]; do case "$1" in
  --drop-config) drop_cfg=1;; --branch) branch="$2"; shift;; *) echo "unknown arg $1" >&2; exit 2;; esac; shift; done
command -v git-filter-repo >/dev/null || { echo "need git-filter-repo (brew install git-filter-repo)" >&2; exit 1; }
[ -e "$dest" ] && { echo "$dest exists; pick a new directory" >&2; exit 1; }

# --no-local: real object copy, so the rewrite can't share/alter objects of the source repo
git clone --no-local --branch "$branch" --single-branch "$src" "$dest"
cd "$dest"
[ "$(pwd -P)" = "$(cd "$src" && pwd -P)" ] && { echo "refusing to rewrite the source checkout" >&2; exit 1; }
paths=(--path engine/ref_src/)
[ $drop_cfg = 1 ] && paths+=(--path engine/config.json)
git filter-repo --force --invert-paths "${paths[@]}"
# filter-repo drops origin on purpose; point the submodule back at its public URL (unchanged in .gitmodules)
git submodule update --init --recursive 2>/dev/null || echo "note: run 'git submodule update --init' after adding a remote" >&2

echo "--- verify: no stripped path in any commit"
left=$(git log --all --name-only --format= | sort -u | grep -E '^engine/ref_src/' || true)
[ -n "$left" ] && { echo "FAILED, still present:"; echo "$left"; exit 1; }
echo "ok: engine/ref_src/ absent from history ($(git rev-list --count HEAD) commits)"
grep -rn "ref_src" --include=*.md --include=*.py --include=*.c --include=*.sh . 2>/dev/null | grep -v third_party \
  | sed 's/^/mentions (doc refs, fine to keep or reword): /' | head -20 || true
echo "next: cd $dest && make && make test && git remote add origin <new-url> && git push -u origin $branch"
