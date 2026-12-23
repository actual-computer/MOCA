# Licensing audit (pre-release, 2026-12-22)

Scope: everything tracked in this repo and its history, plus what `nemotron-metal pull` fetches. Not legal advice;
have Actual's counsel confirm before the public flip.

## Our code
Engine (`engine/`, `metal/`, `kernels/`, `weights/`, `nemotron-metal`, tests, scripts) is original work, intended
license **Apache-2.0** (`LICENSE`, `NOTICE`). No llama.cpp, MLX or actual-cpp code is included.

Verbatim-copy check: every distinct non-comment line of >= 45 characters (930 lines) from NVIDIA's Python
(`engine/ref_src/*.py` and the checkpoint's `*.py` / `chat_template.jinja`) was searched for in every tracked file
outside `engine/ref_src/` and `third_party/`: **0 hits**. The engine was written against NVIDIA's code as a spec
(independent implementation, not clean-room); comments name the reference functions but do not reproduce code.
Re-run: see "Re-check" below.

## Third-party material in the tree

| path | what | license | redistribution |
|---|---|---|---|
| `third_party/toks` (submodule, v0.4.2) | tokenizer + image preprocessing, C | Apache-2.0 (Actual Computer Inc.); Unicode data under Unicode License v3 (its THIRD_PARTY_NOTICES) | yes; its LICENSE/NOTICE travel with it, attributed in our NOTICE |
| `engine/ref_src/modeling_nemotron_h.py` | NVIDIA/HF modeling code (reference) | Apache-2.0, (c) 2024 HuggingFace, (c) 2025 NVIDIA | yes, with license + notices kept |
| `engine/ref_src/modeling_nemotron_h_omni.py`, `modeling_radio.py`, `configuration_radio.py` | NVIDIA reference code | Apache-2.0, (c) 2026 NVIDIA | yes, with license + notices kept |
| `engine/ref_src/configuration_nemotron_h_omni.py` | NVIDIA reference code | Apache-2.0, (c) 2025 NVIDIA | same |
| `engine/ref_src/hf_quant_config.json`, `engine/ref_src/index.json`, `engine/config.json` | checkpoint metadata (quant config, safetensors index, model config) | Model Materials under OpenMDW-1.1 | yes, OpenMDW requires a copy of the agreement + NVIDIA notices if redistributed |
| `cua-eval/results/*.jsonl`, `cua-eval/traces/grounding_examples.jsonl` | our eval outputs on ScreenSpot-v2 / ScreenSpot-Pro items (may embed instruction text / ids) | datasets' own licenses (check before public) | likely fine as results; verify if they embed dataset images/text verbatim |
| `cua-eval/traces/live_*/*.png` | screenshots of our own local Playwright sandbox app | ours | yes |

Not tracked (local only, gitignored): `models/` (checkpoint and packed weights), `cua-eval/build/nvpkg/` (copies of
NVIDIA processing code for the reference loader), `weights/headers/`.

`git log --all` shows NVIDIA-authored files only under `engine/ref_src/` (the 7 files above) and `engine/config.json`.

## Model: nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4
License (model card front matter and "License/Terms of Use"): **OpenMDW License Agreement v1.1**
(https://openmdw.ai/license/1-1/). Summary:
- Permission "to deal in the Model Materials without restriction" (copyright, patent, database, trade secret), free.
  Model Materials = weights + architecture + related artifacts (data, docs, software) provided under it.
- If you **distribute any portion**, retain (1) a copy of the agreement and (2) all copyright / notices of origin.
- Patent/copyright suit against anyone over the Model Materials terminates your grant.
- No restrictions on outputs. As-is, no warranty; you clear any third-party rights yourself.

Consequences:
- Redistributing a repacked checkpoint (`<model>-m5pack`) **is permitted** if it ships with the OpenMDW-1.1 text and
  NVIDIA's notices (model card attribution). Still recommended default: `nemotron-metal pull` downloads from NVIDIA's
  HF repo and repacks locally, so users accept NVIDIA's terms at the source and we host nothing (~75 GB).
- NVIDIA's HF repo may be gated / require accepting terms on huggingface.co; `pull` surfaces that (HF_TOKEN).
- Trademark: "NVIDIA" / "Nemotron" are NVIDIA marks; neither license grants trademark rights. Use the names only to
  describe compatibility ("runs NVIDIA Nemotron 3.5 Super VL"), not as our product name. `nemotron-metal` is a
  descriptive name but has some brand risk; `actual-metal` avoids it (Justin's call).

## NOCA harness (github.com/NVIDIA/NOCA)
Apache-2.0, (c) 2026 NVIDIA. Using it to benchmark imposes nothing on this repo. If we vendor or modify any of it,
keep its LICENSE and notices and mark modified files (Apache 4(b)).

## actual-cpp
Only benchmarked (compare/actual-cpp/: our scripts, results, a patch to *our* engine). No actual-cpp / llama.cpp code
is included, so no MIT attribution is required; NOTICE mentions it for credit of the chunked-SSD-scan idea only.

## Decision for Justin
NVIDIA's Python in `engine/ref_src/` is Apache-2.0, so **history rewriting is not legally required**: keeping it is
allowed with its headers (already intact) and our NOTICE. Reasons to strip anyway: cleaner "independent engine"
story, smaller surface, no NVIDIA code in an Actual repo. `scripts/strip-for-release.sh` does that on a fresh clone
(never on main) and also drops the checkpoint metadata JSONs; `engine/config.json` is kept by default (the engine
reads it), pass `--drop-config` to remove it too (the engine then reads the model dir's config.json).

## Release checklist (licensing)
- [ ] Choose: strip `engine/ref_src/` (run the script, push the stripped clone to the Actual org) or keep it.
- [ ] Copyright line in NOTICE: "Actual Computer Inc." (or Justin) — confirm owner.
- [ ] Check ScreenSpot result files for dataset text; drop or keep per dataset license.
- [ ] Product name vs NVIDIA trademark (see above).
- [ ] If shipping repacked weights: include OpenMDW-1.1 text + NVIDIA model card notice in the weights repo.

## Re-check
```
python3 scripts/check-verbatim.py   # exits 1 on any >= 45-char NVIDIA line found in our sources
```
