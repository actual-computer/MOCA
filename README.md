# MOCA

**Metal Open Computer Agent.** NOCA's model on a Mac: a from-scratch C + Metal inference engine for **NVIDIA Nemotron 3.5 Super VL (120B-A12B, NVFP4)** on an Apple
**M5 Max with 128 GB**. Text and screenshots in, OpenAI-compatible server out. No llama.cpp, MLX or PyTorch at
runtime.


> MOCA is based on NVIDIA's [NOCA](https://github.com/NVIDIA/NOCA) (NVIDIA Open Computer Agent): same idea, same model, brought to Apple silicon with Metal. The inference engine is our own code (no NOCA source is included); NOCA is Apache-2.0 and is credited in NOTICE. MOCA is an independent project and is not affiliated with or endorsed by NVIDIA.

## Requirements
- Apple M5-class Mac (M5 Max tested) with **128 GB** unified memory. Other machines are refused up front.
- macOS with Xcode command-line tools (`xcode-select --install`; Metal compiler via `xcrun metal`).
- [`uv`](https://docs.astral.sh/uv/) (used only by `pull` for the download and the one-time repack).
- ~150 GB free disk during `pull` (71 GB checkpoint + 75 GB repacked); the checkpoint can be deleted afterwards
  except `tokenizer.json`, `preprocessor_config.json` and `config.json`.

## Install
```
git clone --recursive https://github.com/<org>/moca
cd moca
make                      # builds third_party/toks, the Metal library and the engine
./moca check    # hardware + file status
./moca pull     # download nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 and repack (~10 min after download)
```
Weights live in `models/` (override with `NEMOTRON_METAL_MODELS=/path`). If Hugging Face asks you to accept the
model's terms, do that on huggingface.co and set `HF_TOKEN`.

## Run
```
./moca run "Explain NVFP4 in two sentences."
./moca run "Click the sign-in button. Answer with coordinates." --image screenshot.png
./moca run "..." --think --n 2048 --bench      # reasoning on, longer budget, timings JSON on stderr
```
Greedy decoding uses the model's MTP head for speculative decoding by default (same output as plain greedy;
`--no-spec` turns it off). `--temp T --top-p P` samples instead.

## Serve (OpenAI-compatible)
```
./moca serve --port 8080
curl localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": [
     {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -i shot.png)"'"}},
     {"type": "text", "text": "Where is the search box?"}]}],
  "max_tokens": 256, "stream": true}'
```
- `POST /v1/chat/completions` (`messages`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `stream`,
  `think` or `chat_template_kwargs.enable_thinking`), `GET /v1/models`, `GET /health`. Responses include `usage`
  and engine `timings`.
- Images: `image_url` as a base64 `data:` URL (PNG/JPEG/GIF/WebP). Remote URLs are not fetched.
- One request runs at a time; others queue.
- Any OpenAI client works with `base_url="http://localhost:8080/v1"` and any API key.

## Performance (M5 Max, 128 GB)
| | moca | reference |
|---|---|---|
| greedy decode | ~49.8 tok/s (86% of the 58.1 tok/s bandwidth roofline) | MLX q8: 31.8; actual-cpp (llama.cpp fork, GGUF): 22.9 |
| MTP speculative decode | ~73 tok/s avg, 81.9 best | actual-cpp MTP: 35-52 |
| prefill | ~1,090 tok/s text, ~950 tok/s screenshot prompts | actual-cpp: 740-810 |
| vision, 1280x800 screenshot (1,000 tokens) | 0.63 s | actual-cpp: 0.59 s (half-precision attention) |
| screenshot -> first action, 1280x800 | ~1.1-1.9 s end to end | |
| ScreenSpot-v2 (204 stratified items) | 90.69% | |
| ScreenSpot-Pro (96 stratified items) | 37.5% (95% CI 28.5-47.5) | NVIDIA reports 42.25 (NVFP4, full set) |

Provenance: every number is from a command run on S2-MacbookPro-M5 in December 2026 (best of 3 on an idle GPU unless
stated); raw logs in `bench/results.jsonl`, `engine/test/results/`, `cua-eval/results/`, `compare/actual-cpp/`, method
and caveats in HANDOFF.md, NOTES-G.md and NOTES-ACPP.md. Accuracy gate vs the BF16-dequantized reference
(CONTRACT.md v1.1): top-1 agreement 98.86%, mean KL 0.00048.

## Limits
- One model, one machine class. No multi-GPU, no other Macs, no other models.
- Server: single stream; one image per request; the engine renders one system + one user turn, so earlier turns of a
  conversation are folded into the user message as a transcript; no tool-call parsing.
- Output arrives when generation finishes (the engine is not yet token-streaming to the server; SSE framing is in
  place). Each request starts the engine (~1 s of Metal init over the page-cached weights).
- Context is bounded by prompt + `max_tokens`; very long contexts are untested.

## Development
`make test` runs the CPU tiny-model golden test, toks tokenizer parity on the gate prompts, CLI checks and the
license verbatim check; `make test-serve` exercises the server on real weights. Agent-facing docs: HANDOFF.md.

## License
Apache-2.0 (LICENSE, NOTICE). Model weights are NVIDIA's, under the OpenMDW License 1.1, downloaded by `pull`, not
redistributed. NVIDIA and Nemotron are trademarks of NVIDIA Corporation; this project is not affiliated with NVIDIA.
See LICENSING-AUDIT.md.
