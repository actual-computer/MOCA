![Red hands holding a glowing panel with the Actual Computer mark](docs/moca-banner.jpg)

# MOCA

**Metal Open Computer Agent.** NOCA's model on a Mac: a from-scratch C + Metal inference engine for **NVIDIA Nemotron 3.5 Super VL (120B-A12B, NVFP4)** on an Apple **M5 Max with 128 GB**. Text and screenshots in, OpenAI-compatible server out. No llama.cpp, MLX, or PyTorch at runtime.

> MOCA is based on NVIDIA's [NOCA](https://github.com/NVIDIA/NOCA) (NVIDIA Open Computer Agent): same idea, same model, brought to Apple silicon with Metal. The inference engine is our own code (no NOCA source is included); NOCA is Apache-2.0 and is credited in [NOTICE](NOTICE).

## Getting Started

### Prerequisites

- **Hardware:** Apple M5-class Mac (M5 Max tested) with **128 GB** unified memory. Other machines are refused up front (`./moca check` exits 3).
- **Toolchain:** macOS with Xcode Command Line Tools (`xcode-select --install`, providing `xcrun metal` and `clang`).
- **Download helper:** [`uv`](https://docs.astral.sh/uv/) (used only by `./moca pull` to download and repack weights).
- **Disk space:** ~150 GB free during `pull` (71 GB checkpoint + 75 GB repacked). After repacking, you can delete the raw safetensors shards and keep only `tokenizer.json`, `preprocessor_config.json`, and `config.json`.

### 1. Clone and build

```bash
git clone --recursive https://github.com/actual-computer/MOCA.git
cd MOCA
make                      # builds third_party/toks, the Metal library, and the engine
```

### 2. Check your machine and pull weights

```bash
./moca check              # verifies M5-class hardware, 128 GB RAM, and model files
./moca pull               # downloads nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 and repacks (~10 min)
```

Weights are stored in `models/` (override with `NEMOTRON_METAL_MODELS=/path/to/models`). If Hugging Face requires accepting the model terms, accept them on huggingface.co and export `HF_TOKEN` before running `./moca pull`.

### 3. Run a prompt or screenshot

```bash
./moca run "Explain NVFP4 in two sentences."
./moca run "Click the sign-in button. Answer with coordinates." --image screenshot.png
./moca run "Solve this step by step." --think --n 2048 --bench
```

Greedy decoding uses the model's MTP head for speculative decoding by default (bit-exact with plain greedy; pass `--no-spec` to disable). Pass `--temp T --top-p P` to sample instead.

### 4. Start the OpenAI-compatible server

```bash
./moca serve --port 8080
```

Test it with `curl`:

```bash
curl http://127.0.0.1:8080/health

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -i shot.png)"'"}},
        {"type": "text", "text": "Where is the search box?"}
      ]
    }],
    "max_tokens": 256,
    "stream": true
  }'
```

- **Endpoints:** `POST /v1/chat/completions` (`messages`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `stream`, `think` or `chat_template_kwargs.enable_thinking`), `GET /v1/models`, `GET /health`. Responses include `usage` and engine `timings`.
- **Images:** Pass `image_url` as a base64 `data:` URL (PNG/JPEG/GIF/WebP). Remote URLs are not fetched.
- **Concurrency:** One request runs at a time; concurrent requests queue.
- **Clients:** Any OpenAI-compatible client works with `base_url="http://127.0.0.1:8080/v1"` and any API key.

In `serve` mode, MOCA stays loaded between requests and reads only what is new in the conversation. When a request brings a new screenshot, it reads everything after the system prompt again. `--no-cache` turns this off; `--ctx N` fixes the context size instead of growing it on demand. On the GPU, logits can differ slightly from a fresh read because the prompt is read in different pieces.

### 5. Use with Hermes, omp, Claude Code, or Codex

See **[AGENTS.md](AGENTS.md)** for the agent workflow guide (derived from NOCA): starting and health-checking `moca serve`, computer-use screenshot-to-action loops, coordinate handling, and safety rules.

## Performance (M5 Max, 128 GB)

| Metric | MOCA | Reference |
|---|---|---|
| Greedy decode | ~49.8 tok/s (86% of 58.1 tok/s bandwidth roofline) | MLX q8: 31.8; actual-cpp (GGUF): 22.9 |
| MTP speculative decode | ~73 tok/s avg, 81.9 best | actual-cpp MTP: 35-52 |
| Prefill | ~1,090 tok/s text, ~950 tok/s screenshot prompts | actual-cpp: 740-810 |
| Vision, 1280x800 screenshot (1,000 tokens) | 0.63 s | actual-cpp: 0.59 s (half-precision attention) |
| Screenshot -> first action, 1280x800 | ~1.1-1.9 s end to end | |
| ScreenSpot-v2 (204 stratified items) | 90.69% | |
| ScreenSpot-Pro (96 stratified items) | 37.5% (95% CI 28.5-47.5) | NVIDIA reports 42.25 (NVFP4, full set) |

Provenance: every number was measured on an Apple M5 Max (128 GB) in December 2026 (best of 3 on an idle GPU unless stated). Raw logs live in `bench/results.jsonl`, `engine/test/results/`, `cua-eval/results/summary.txt`, and `compare/actual-cpp/`; methodology and caveats are in `NOTES-G.md` and `NOTES-ACPP.md`. Accuracy gate vs the BF16-dequantized reference (`CONTRACT.md` v1.1): top-1 agreement 98.86%, mean KL 0.00048.

## Limits

- One model, one machine class. No multi-GPU, no other Macs, no other models.
- Server: single stream; one image per request; the engine renders one system + one user turn, so earlier turns of a conversation are folded into the user message as a transcript; no tool-call parsing.
- One-shot `moca run` starts the engine per call (~1 s of Metal init over page-cached weights); `moca serve` keeps it loaded.
- Context is bounded by prompt + `max_tokens`; very long contexts are untested.

## Development and Contributing

`make test` runs the CPU tiny-model golden test, `toks` tokenizer parity on the gate prompts, CLI checks, and the license verbatim check. `make test-serve` exercises the server on real weights.

See [CONTRIBUTING.md](CONTRIBUTING.md) for pull request evidence requirements and DCO sign-off, and [SECURITY.md](SECURITY.md) for reporting vulnerabilities.

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Model weights are NVIDIA's, under the OpenMDW License 1.1, downloaded by `pull` and not redistributed. NVIDIA and Nemotron are trademarks of NVIDIA Corporation; this project is not affiliated with NVIDIA. See [LICENSING-AUDIT.md](LICENSING-AUDIT.md).
