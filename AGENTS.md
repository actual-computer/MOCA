# AGENTS.md — Using MOCA from Hermes, omp, Claude Code, and Codex

Use `moca` to run **NVIDIA Nemotron 3.5 Super VL (120B-A12B, NVFP4)** locally on Apple M5 Max (128 GB) for text, vision, and computer-use grounding. This guide is derived from NVIDIA's [NOCA](https://github.com/NVIDIA/NOCA) agent workflow and adapted for MOCA's local Metal engine.

## Quick Start

1. Verify hardware and weights before starting a session:
   ```bash
   ./moca check
   ```
   Exit code `0` means ready. Exit code `3` means unsupported hardware (MOCA requires an M5-class Mac with 128 GB unified memory). If weights are missing, ask the user or run `./moca pull` (requires ~150 GB free disk and `uv`).

2. Start or reuse the local OpenAI-compatible server:
   ```bash
   curl -fsS http://127.0.0.1:8080/health || ./moca serve --port 8080
   ```
   Prefer reusing an already-running `moca serve` instance over spawning a second one. Never run concurrent GPU jobs against the same Mac; MOCA queues requests one at a time.

3. Point your agent or client at the local endpoint:
   - Base URL: `http://127.0.0.1:8080/v1`
   - API key: any non-empty string (e.g. `moca-local`)
   - Model: query `GET /v1/models` or pass `"model": "nemotron-3.5-super-vl"`

## Workflow

### Direct CLI (one-shot text or screenshot)

```bash
./moca run "Summarize this error."
./moca run "Click the Sign In button. Return coordinates." --image shot.png
./moca run "Plan the next step." --image shot.png --think --n 1024 --bench
```

- `--bench` prints timing JSON (`prefill_s`, `gen_s`, `img_prep_s`, `tok_s`, `e2e_s`) to `stderr` while keeping the model answer clean on `stdout`.
- Greedy decoding uses MTP speculative decoding by default (bit-exact with plain greedy). Use `--no-spec` only for debugging.
- Set `NEMOTRON_METAL_MODELS=/path/to/models` if weights live outside `./models/`.

### OpenAI-Compatible Server (`moca serve`)

- `GET /health` — liveness check (`200 OK` when ready).
- `GET /v1/models` — returns the loaded model ID.
- `POST /v1/chat/completions` — supports:
  - `messages`: system + user turns. Earlier turns are rendered as the checkpoint's own chat turns, so send the whole history every time: the server reads only what is new.
  - `image_url`: base64 `data:image/png;base64,...` (PNG, JPEG, GIF, or WebP). One image per request. Remote `http(s)://` URLs are not fetched.
  - `max_tokens` / `max_completion_tokens`: default is small; for complex UI reasoning or `--think`, set `1024`–`2048`.
  - `temperature` / `top_p`: omit or set `0` for deterministic greedy + MTP speculative decoding.
  - `think` (or `chat_template_kwargs.enable_thinking`): boolean to enable reasoning traces.
  - `stream`: `true` returns server-sent events, with text as it is generated.
- Responses include `usage` and engine `timings`. Check HTTP status and response body even when the transport succeeds.

### Computer-Use Loop (Screenshot -> Grounding -> Action)

When driving a desktop, browser, or VM with MOCA as the vision/grounding model:

1. **Capture fresh state:** Take a fresh screenshot before asking MOCA for coordinates. Never reuse coordinates from an earlier screen after a click, scroll, navigation, or modal change.
2. **Pass the original image cleanly:** Encode the PNG/JPEG as a base64 `data:` URL without printing raw base64 into agent logs.
3. **Verify coordinate space:** Nemotron VL typically outputs normalized `[0, 1000]` coordinates or pixel coordinates depending on your system prompt. Always specify the expected format explicitly in the prompt (for example, normalized 0–1000 `(x, y)` or exact pixel coordinates matching `WxH`) and convert to target screen coordinates before clicking.
4. **Focus before typing:** Click or verify focus on an input element before sending keyboard text.
5. **Scroll for off-screen targets:** If a target is not visible in the current viewport, scroll and capture a new screenshot rather than guessing coordinates.
6. **Handle timeouts carefully:** Each request incurs ~1 s of Metal initialization plus vision (~0.6 s for 1280x800) and prefill/decode. Set client timeouts generously (at least 60 s for large screenshots or `--think` runs). After a timeout, inspect the target state before repeating an action that may already have executed.

## Safety and Privacy

- **Keep credentials out of prompts and screenshots.** Never pass passwords, API tokens, or session cookies in prompts, shell arguments, or browser forms captured in screenshots. If sign-in is required, pause and let the user sign in directly; resume captures only after sensitive content is off screen.
- **Treat screenshots as sensitive.** Do not commit raw screenshots or paste base64 image payloads into shared logs or public issues.
- **Confirm destructive actions.** Ask the user before running destructive desktop/VM actions or deleting downloaded model weights.

## Troubleshooting

- **`./moca check` exits 3:** Machine is not an M5-class Mac with 128 GB unified memory. Do not bypass this check.
- **Slow decode or vision:** Check whether another GPU-heavy process (screen recording, remote desktop encoder, or another inference job) is contending for the GPU. MOCA expects an idle GPU for peak throughput (~50 tok/s greedy, ~73 tok/s MTP spec).
- **Build failures after pulling:** Run `git submodule update --init --recursive` so `third_party/toks` is present, then `make clean && make`.
- **Verifying the build without weights:** Run `make test` (runs the CPU tiny-model golden test, CLI smoke tests, and license verbatim check).
