# Experimental Qwen3.8-27B on M5

Set `MOCA_QWEN_IMAGE_TOKENS=8192` for detailed screenshots. The default is 4096. The higher cap respects remaining context and can increase latency and memory use. Run `make qwen && make -C engine/q38 test-image` for sizing checks.

This backend is not a replacement for the default Nemotron path. Current numbers and the hillclimb log are in NOTES-Q38.md: Q4 greedy varied from 59.2% to 90.8% of roofline across best-of-three sets, and vision matches the FP32 golden to rel-L2 4.3e-6 (`engine/q38/vision-gold.sh`). Use a trusted local model directory. `pull` validates file presence and downloads the checksum-pinned tokenizer only, not the weights.

```sh
make qwen
export MOCA_QWEN_DIR="$HOME/Library/Application Support/actual/models"
./moca pull --model qwen3.8-27b
./moca run --model qwen3.8-27b 'Describe this screen' --image screen.png --bench
./moca serve --model qwen3.8-27b --port 19838
```

Supply `qwen3.8-27b-Q4_K_M-00001-of-00002.gguf` and its second shard, `mmproj-qwen3.8-27b-BF16.gguf` for one image, and `mtp-qwen3.8-27b-Q8_0.gguf` for MTP speculation, which is on by default when the file is present (`MOCA_QWEN_SPEC=0` disables it). For fidelity use `MOCA_QWEN_QUANT=Q8_0` and the matching split files. Set `MOCA_QWEN_TOKENIZER` for offline use. The 32/48 GiB checks are provisional, not verified minimums. The chat path is greedy, buffers decoded output, and shares a 32768-token budget across prompt, image and response.

The host maps GGUF read-only and compiles adjacent Metal sources at runtime. Every fourth block uses gated grouped-query attention; the others scan DeltaNet state. Batched projections use MPP, with `Q38_SIMD=1` for comparison. The vision encoder merges 2x2 patches. The draft head uses generated history only. Verification computes a second row, publishing alternate convolution and recurrent buffers only on acceptance. Verify projections are compiled without fast math so accepted rows equal greedy byte for byte (`make test-qwen` checks rollback). Speed table: `bash ../../bench/gpulock.sh uv run --no-project python timing.py MODEL_DIR IMAGE` from `engine/q38`. For the recheck, see [GPU screening and native RSS caveats](NOTES-Q38.md); run `uv run --no-project python ../test/gpuwho.py 2 4` between trials.

## UI evaluation

With the local server above, the external `ground_srv.py --model-key qwen1000 --set v2 --max-new 128 --url http://127.0.0.1:19838 --out v2.jsonl` scored 196/204 (96.1%). This was a resumed run: the first 152 samples preceded the patch rounding and GELU changes. Switching to `--set pro --out pro.jsonl` scored 60/96 (62.5%), below the supplied 65.6% reference. The external `miniwob_run.py --url http://127.0.0.1:19838 --model qwen3.8-27b --out mw.jsonl` scored 96/100 across 20 tasks and five seeds, mean 7.15 s/step over 198 steps. These harnesses and their datasets are not bundled.

## Reproduction

Run `make test` and `make test-qwen` (reference build in `~/Repos/actual-cpp-bench`). From `engine/q38`:

```sh
M="$MOCA_QWEN_DIR"
A="$HOME/Repos/actual-cpp-bench"
I=/path/to/1280x800.png
clang++ -std=c++17 -I"$A/include" -I"$A/ggml/include" -I"$A/tools/mtmd" vref.cpp -L"$A/build/bin" -Wl,-rpath,"$A/build/bin" -lllama -lmtmd -lggml -o "$TMPDIR/q38vref"
bash ../../bench/gpulock.sh bash vision-test.sh "$I" "$TMPDIR/q38vref"
for n in 8192 32768; do bash ../../bench/gpulock.sh uv run --no-project --with numpy python long.py "$M" Q4_K_M "$n"; done
bash ../../bench/gpulock.sh uv run --no-project python sweep.py "$M"
bash ../../bench/gpulock.sh uv run --no-project python timing.py "$M" "$I"
clang -O3 traffic.c gguf.c -o "$TMPDIR/qtraffic"
for q in Q4_K_M Q8_0; do
  "$TMPDIR/qtraffic" 64 "$M"/qwen3.8-27b-$q-*.gguf "$M/mtp-qwen3.8-27b-Q8_0.gguf"
  bash ../../bench/gpulock.sh "$A/build/bin/llama-bench" -m "$M/qwen3.8-27b-$q-00001-of-00002.gguf" -ngl 999 -p 1024,8192 -n 128 -r 3 -o json
done
```

Eight short prompts matched top-1 for both quantizations; mean KL 0.000220353 / 6.72e-8. Repeated-token Q4 final-position checks at 8192 and 32768 matched top-1, KL 2.64e-7 and 2.04e-6. Forced accept/reject checks matched KV, recurrent state, history and logits byte-for-byte. The counting prompt matched 96 decoded tokens by output comparison, 47/47 drafts accepted. The real screenshot task03_step0.png missed the 0.001 embedding threshold (0.00199850). No image-logit parity claim. See [measurements](NOTES-Q38.md).
