#!/bin/bash
# X: actual-cpp (llama.cpp fork) on Nemotron 3.5 Super VL NVFP4 GGUF, M5 Max. Run under bench/gpulock.sh.
# usage: compare/actual-cpp/bench.sh [tg|pp|batched|vision|spec|all]
set -u
A=${ACPP:-$HOME/Repos/actual-cpp-bench}; B=$A/build/bin
M=$A/gguf/NVFP4/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-00001-of-00003.gguf
MM=$A/gguf/mmproj-BF16.gguf
D=$A/gguf/LiLiCorr/lilicorr-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.gguf
IMG=$(cd "$(dirname "$0")/../.." && pwd)/cua-eval/traces/live_ref/task01_final.png   # 1280x800
O=$(dirname "$0")/results; mkdir -p "$O"
what=${1:-all}
case $what in tg|all)
  $B/llama-bench -m $M -ngl 99 -fa 1 -p 0 -n 128 -r 3 -o md 2>&1 | tee $O/tg.md ;; esac
case $what in pp|all)
  $B/llama-bench -m $M -ngl 99 -fa 1 -p 512,1024,3072 -n 0 -ub 2048 -b 2048 -r 3 -o md 2>&1 | tee $O/pp.md ;; esac
case $what in batched|all)
  $B/llama-batched-bench -m $M -ngl 99 -fa on -c 16384 -b 2048 -ub 2048 -npp 512,3072 -ntg 64 -npl 1,2,4 2>&1 | tee $O/batched.txt ;; esac
case $what in vision|all)
  for i in 1 2 3; do
    $B/llama-mtmd-cli -m $M --mmproj $MM -ngl 99 -fa on --image "$IMG" -p "Describe the screen in one sentence." -n 32 --temp 0 2>&1 \
      | grep -E "encoded in|decoded in|image|eval time|prompt eval" ; done | tee $O/vision.txt ;; esac
case $what in spec|all)
  # MTP head embedded in the GGUF? and LiLiCorr drafter: measured via llama-speculative-simple if the spec type is accepted.
  $B/llama-speculative-simple -m $M -md $D -ngl 99 -ngld 99 -fa on --spec-type draft-lilicorr -p "Write a short Python function that reverses a linked list, with comments." -n 256 --temp 0 2>&1 | tail -25 | tee $O/spec_lilicorr.txt ;; esac
