# cua-eval: is the from-scratch engine a working computer-use agent?

Short answer: yes. The engine's own vision tower matches the reference to ~1e-5. Its language model gives the
same click points as the MLX reference. On GUI grounding it scores within NVIDIA's published range. It also drove
a sandboxed browser to complete 7 of 10 scripted tasks. The blocker for real use is speed, not correctness: the C
vision tower runs on the CPU and takes minutes per screenshot. Every number below comes from a file in `results/` or
`traces/`, and `python summarize.py` reprints them.

## Results

| benchmark | n | our engine | reference (MLX + same vision rows) | NVIDIA published (this checkpoint) |
|---|---|---|---|---|
| ScreenSpot-Pro (stratified 8 x 12 strata) | 96 | 37.5% (95% CI 28.5-47.5) | same hit/miss as the engine on 12/12 items | 42.25 NVFP4, 43.53 BF16 [1] |
| ScreenSpot-v2 (stratified 34 x 6 strata) | 204 | 90.2% (95% CI 85.3-93.6) | same hit/miss as the engine on 12/12 items | not published for Super. Nano Omni 30B (a different, smaller model) scores 93.4 [2] |
| OSWorld-Verified | - | not run (needs VMs) | - | 51.14 BF16 / 52.3 NVFP4 (card), 52.14 [1] |
| live sandbox, 10 tasks (reference-tower vision) | 10 | 7/10 succeeded | - | - |
| live sandbox, engine-native vision (CPU tower) | 3 | 3/3 succeeded | - | - |

Other computer-use agents, as published (we called no paid APIs):
- Claude Opus 4.8: ScreenSpot-Pro 82.3% with no tools and 87.9% with Python tools; OSWorld-Verified 83.4% [3].
- On ScreenSpot-Pro, Nemotron 3.5 Super VL is roughly half of Claude Opus 4.8.

Per-stratum ScreenSpot accuracy:

| ScreenSpot-Pro | icon | text |
|---|---|---|
| CAD | 0/8 | 2/8 |
| Creative | 1/8 | 6/8 |
| Dev | 1/8 | 5/8 |
| OS | 2/8 | 5/8 |
| Office | 3/8 | 6/8 |
| Scientific | 1/8 | 4/8 |

| ScreenSpot-v2 | icon | text |
|---|---|---|
| desktop | 79.4% | 97.1% |
| mobile | 85.3% | 91.2% |
| web | 88.2% | 100% |

Sources:
- [1] NVIDIA, *Nemotron 3.5 Super and Lightning* technical report. Table 23 (p.43) reports ScreenSpot Pro at 43.53 (BF16) and 42.25 (NVFP4). Table 10 reports OSWorld 52.14. The model card's benchmark table reports OSWorld-Verified at 51.14 / 52.3. https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf
- [2] *Nemotron 3 Nano Omni*, arXiv:2604.24954, Table 7: ScreenSpot-v2 93.4 (reasoning off) and 92.8 (reasoning on). This is a different model.
- [3] *Claude Opus 4.8 System Card*, sections 8.12.5 and 8.12.6. https://assets.claude.com/0f0c97ad20d8005706296bd92aa1c27c6b2f4f61.pdf

Caveats on comparability:
- Neither the model card nor the technical report gives a grounding prompt or a coordinate convention. NVIDIA's ScreenSpot-Pro harness, including its thinking mode, is unpublished. Our 37.5% versus their 42.25 is within our confidence interval, so there is no evidence of an engine deficit.
- We ran 96 of the 1,581 Pro items, not the full set.

## What the model card specifies (and does not)

- **Prompt format.** ChatML chat template from `chat_template.jinja`: `<|im_start|>role\n...<|im_end|>`. The image
  becomes `<img>` plus N `<image>` tokens (id 18) plus `</img>`, with N = patches / 4. Non-thinking mode is
  `enable_thinking=False`, which renders as `<think></think>`.
- **Tools.** Tools use a Qwen3-coder-style `<tools><function>…` XML block, parsed with `--tool-call-parser qwen3_coder`.
- **Computer use.** The card has no computer-use or grounding schema and no coordinate convention. The technical
  report says only that OSWorld runs with screenshots only, pyautogui actions, and up to 100 steps.
- **Image preprocessing.** Each image is resized to a single dynamic-resolution tile of 1024-13312 patches of 16 px
  (torch bicubic, antialias), normalized with CLIP mean and std. Pixel-shuffle 0.5 then gives 256-3328 tokens.
- **Coordinate convention (measured, not specified).** Asked for a click position, the model answers in
  **[0, 1000]-normalized** coordinates.
  - On our test app, "Export CSV" (center 659,456 px on a 1280x800 page) came back as `(510, 566)`,
    `<point>[(510, 568)]</point>`, `{"x": 510, "y": 568}` and `pyautogui.click([510, 566])` across four prompt styles
    (`probe.py`).
  - Reading the answers as absolute pixels would score 2.9% on v2 and 0% on Pro, so the convention is clearly 0-1000.
  - A few answers came back as [0, 1] fractions (2 of 204 on v2, 2 of 96 on Pro). The benchmark scores them strictly;
    the live agent accepts them.

## Vision path

The engine's C vision tower (`engine/vision.c`: RADIO ViT-H/16, pixel-shuffle, projector) was run on real
screenshots. It was compared with the checkpoint's own `modeling_radio.RadioModel` plus
`NemotronH_Omni_Reasoning_V3VisionProjector` in PyTorch fp32 with the real bf16 weights:

| image | tokens | engine vs reference, rel L2 | min cosine per row | engine CPU time | reference time |
|---|---|---|---|---|---|
| test app 1280x800 | 1000 | 9.2e-6 | 0.9999998 | 251 s (18 threads) | 9.1 s torch CPU, 1.3 s torch MPS |
| ScreenSpot-v2 desktop_6 960x540 | 510 | 4.6e-6 | - | 106 s | 3.3 s CPU |
| ScreenSpot-v2 desktop_183 1600x1116 | 1750 | 9.6e-6 | - | 928 s (machine busy) | 23 s CPU |

- The reference tower on MPS agrees with the engine to 4.6e-6 to 9.7e-6.
- On the two ScreenSpot items, engine-native rows and reference rows gave the same answer point.
- Screenshot latency is the problem. The engine's vision runs one GEMV per row on the CPU, so it is about 25x slower
  than PyTorch on the CPU and about 200x slower than MPS. That is 4 minutes for a 1280x800 screenshot and 15+ minutes
  for a 1080p-class one at full card resolution.
- Because of that, the benchmarks feed the engine's LM vision rows from the reference tower on MPS. This substitution
  is exact to ~1e-5. The live suite also ran 3 tasks with engine-native vision end to end.

## Parity with the reference LM

`mlx_ref.py` runs A's MLX baseline (`ref/mlx_nemotron.py`: this checkpoint, NVFP4 experts native, FP8 as q8) with
the same prompt ids and the same vision rows. Over 24 items (12 v2, 12 Pro, one or two per stratum):
- MLX and the engine agree on hit/miss for 24/24 items.
- Every answer point is within 10/1000 of the engine's, with a median difference of 0.
- 13/24 answers are byte-identical. The rest differ in wording or by one or two units (e.g. (238,66) vs (240,68)),
  which is consistent with the near-tie flips eval/ already documents.

## Live sandbox test (`agent.py`)

Setup:
- `app/index.html` is served on 127.0.0.1 and driven by headless Chromium (Playwright) at a 1280x800 viewport. The
  real desktop is never touched.
- Each step: screenshot, vision rows, engine LM, one pyautogui-style action (`click(x,y)` / `write("…")` /
  `press(…)` / `scroll(dy)` / `done()`), execute in the page, then check success in the DOM.
- Coordinates are 0-1000, at most 8 steps per task, greedy decoding, non-thinking mode.
- Results are in `traces/live_ref/` (10 tasks) and `traces/live_engine/` (3 tasks, engine-native vision). Each task
  has its JSON trace plus every screenshot.

| # | task | reference-tower vision | engine-native vision |
|---|---|---|---|
| 1 | click Save | OK, 1 step | OK, 1 step |
| 2 | click purple tile | OK, 1 step | - |
| 3 | Reports (top nav) | OK, 1 step | OK, 1 step |
| 4 | Billing (sidebar) | OK, 1 step | - |
| 5 | type full name | OK, 2 steps (click in [0,1] fractions, then write) | - |
| 6 | type email | OK, 2 steps | OK, 3 steps (wrote before focusing, then clicked and wrote) |
| 7 | choose Japan in dropdown (below the fold) | FAIL: clicked the visible Full name field, typed "Japan", said done | - |
| 8 | tick newsletter (below the fold) | FAIL: answered done() at step 0 | - |
| 9 | scroll to Danger zone, click Archive | OK, 3 steps (scroll, scroll, click) | - |
| 10 | log in (demo_user / hunter2) | FAIL: typed both strings without clicking a field, clicked Sign in, said done | - |

- Per-step LM time was 17.6 s median, measured on a GPU shared in turns with another agent. Treat it as orientation,
  not a benchmark.
- Engine-native vision added a median of 434 s per step.

Example trace, task 9 (`traces/live_ref/task09.json`):
```
step0 model: scroll(1000)                  -> page scrolls
step1 model: scroll(1000)                  -> page scrolls
step2 model: click(310, 894)               -> clicked:btn-archive  SUCCESS
```
Example failure, task 10 (`traces/live_ref/task10.json`):
```
step0 model: write("demo_user")            -> nothing focused, keystrokes lost
step1 model: write("hunter2")
step2 model: click(x=274, y=374)           -> Sign in pressed with empty fields ("Invalid credentials")
step3 model: done()                        -> claims success
```

## Verdict

Functionality:
- The engine works as a computer-use agent backend. Vision matches the reference to 1e-5, the LM matches MLX
  item-for-item, and the grounding accuracy matches what NVIDIA reports for this checkpoint.
- ScreenSpot-Pro: 37.5% (n=96) against 42.25 published.
- ScreenSpot-v2: 90.2% (n=204).
- Live: single-click and click-then-type tasks work. Every engine-native task succeeded.

Failure modes (the model or our harness, not the engine):
1. **Non-thinking mode still often writes prose before the answer.** 50 of 204 v2 answers and 36 of 96 Pro answers
   overran a 160-token budget. Re-run with 1024 tokens, v2 went from 68.6% to 90.2%. Budget at least ~1k tokens per
   action.
2. **Off-screen targets.** The model does not infer that it must scroll (tasks 7, 8) unless the task says so (task 9).
   It sometimes declares `done()` without evidence.
3. **Focus discipline.** It types before clicking into a field (tasks 6, 10). With only text history and no
   feedback, it cannot notice that the keystrokes went nowhere.
4. **Format drift.** It occasionally answers in [0,1] fractions or prose with no coordinates, despite instructions.
5. **Small icons in pro apps.** 8/48 Pro icon items hit, against 28/48 text items.

Speed (engine issues):
- The C vision tower takes minutes per screenshot. It needs a GEMM (SME2 or Metal); this blocks interactive use.
- Long image prompts prefill at roughly 50-120 tok/s on Metal in our runs, about 25-60 s for a 3k-token screenshot.
  These timings were taken on a shared machine and are not benchmark numbers.

## Reproduce

```
cd cua-eval && uv sync
# private engine snapshot + drivers (never touches engine/ or metal/):
git -C .. archive HEAD engine metal kernels | tar -x -C build/snap && (cd build/snap/metal && make) && (cd build/snap/engine && make METAL=1 m5)
#   then compile vis_dump.c and m5vl.c against build/snap/engine/build/*.o (see commands in NOTES-V.md)
python vision_parity.py out/app_1280.png          # vision parity + latency
python ground.py subset --set v2 --per-stratum 34; python ground.py run --set v2
python ground.py subset --set pro --per-stratum 17; python ground.py run --set pro --pick-per-stratum 8
python ground.py run --set {v2,pro} --redo-truncated --max-new 1024 [--pick-per-stratum 8]
python ground.py mlx-jobs --set v2 --pick-per-stratum 2 --max-new 1024   # then:
../ref/.venv/bin/python mlx_ref.py out/mlx_jobs_v2.json out/mlx_v2.jsonl --fp8 q8; python ground.py mlx-score --set v2
python agent.py --vision ref ; python agent.py --vision engine --tasks 1,3,6
python summarize.py
```
Grounding prompt (user turn, image first): `Task: "<instruction>"\nOutput the click position for this task as (x, y).`
Greedy decoding, non-thinking. A click counts as a hit if (x/1000·W, y/1000·H) falls inside the target bbox.
Subsets are deterministic: within each stratum, items are ordered by sha1(id). Pro uses the first 8 per stratum of
the 17-per-stratum list.
