# NOTES-ANE (role ANE: ane/, bench/ane/) — Apple Neural Engine for compute-bound stages

Public APIs only: Core ML programs built with the coremltools 9.0 MIL builder (`bench/ane/.venv`, Python 3.13), run with
`MLModel` from Python or from C through the ObjC bridge `ane/nm5_ane.m` (`make -C ane`). No private ANE APIs.
Every op of every model below was checked to be placed on the Neural Engine (`ane/plan.py`, MLComputePlan).

## Verdict: nothing shipped
No stage is a measured net win, so nothing is wired into the engine and `NM5_ANE=1` changes nothing. The bridge
(`ane/nm5_ane.{h,m}`: load a compiled `.mlmodelc`, fp16 zero-copy inputs via `initWithDataPointer`, outputs via
`outputBackings`) and the build/bench tools stay in ane/ for a future attempt.

| stage | GPU only | ANE only | combined (concurrent) | parity vs fp32 tower | memory | verdict |
|---|---|---|---|---|---|---|
| vision tower 1280x800 (T=4010, 1000 img tokens) | **652 ms** | 2364 ms fp16 / 2174 ms int8 weights | GPU 662 ms while the ANE loops (2368-2397 ms); no intra-image split possible | ANE rel L2 7.4e-3 (fp16), 2.1e-2 (int8); GPU 8.8e-6 | +1.3 GB fp16 copy (+0.7 int8) | ANE 3.6x slower; fails 1e-4 by 74x. No |
| vision 960x544 (T=2050, 510 tokens) | not measured cleanly | 855-869 ms | - | rel L2 4.6e-3-6.0e-3 | per-shape model | No |
| vision 1920x1088 (T=8170, 2040 tokens) | not measured (3.3k tokens: 3.8-4.9 s, phase 5) | 26.1-27.4 s | - | rel L2 6.2e-3-1.4e-2 | per-shape model | No (attention superlinear on the ANE) |
| row split: 38% of each layer's MLP rows on the ANE, rest fp32 | - | MLP block 1536 rows ~4.4 ms (est. from 1336/4010 rows) | est. save <= ~75 ms of 652 before ~32 per-layer handoffs | **4.4e-3** (numpy fp32 tower + ANE MLP rows) | +0.8 GB | fails parity 44x; No |
| prefill dense GEMMs (Mamba in/out_proj shapes, 2048 rows) | phase 5: 15-30 TFLOPS MPP | 7.5 TFLOPS fp16, 12.0 int8 weights | not built | fp16-only ANE math; see row above | +~15 GB fp16 copy of 7.4 GB fp8 dense weights | not built (below) |
| MTP prompt pass / lm_head over prompt | lm_head already last-row only (phase 5); MTP = 1 of 89 layers | - | - | - | MTP experts copy ~1.6 GB | not built: <= ~1-2% upper bound |

ScreenSpot-v2 with ANE vision embeddings (`ane/ss_ane.py`, same m5vl LM binary and prompt flow as cua-eval's ref arm,
33 items at 510/2040 tokens): partial, n=8 of 33 (stopped: the box was shared and each m5vl item took up to 7 min under the lock, the
model being re-paged): ANE-vision hits 6 vs ref-vision hits 6, no flips, median rel L2 5.6e-3. Too few items to
claim accuracy holds, only that fp16 vision did not visibly break grounding on these 8 (`ane/ss_ane.py summary`).

Commands (all run this session; GPU runs held bench/gpulock.sh):
- ANE tower: `bench/ane/.venv/bin/python ane/vit.py build 50 80 [--wq int8] [--qc N] [--att kq]`, then
  `... ane/vit.py run 50 80 cua-eval/out/vp_app_1280.f32 cua-eval/out/vp_app_1280.emb.f32`
  (query chunk 512: 2364 ms; 256: 2375; 1024: 6367; keys-major softmax layout q256: 2571, q128: 2650).
- GPU alone / concurrent: `bench/gpulock.sh bench/ane/vis_concurrent.sh` (visbench best 652.0 ms alone, 661.6 ms with
  the ANE tower looping; ANE 2368-2397 ms per tower during it = unchanged).
- Split parity: `ane/split_parity.py 0 --mode none` (numpy fp32 tower: 9.3e-6, sanity) and `ane/split_parity.py 1536`.
- GEMM throughput: `ane/gemmbench.py 2048 4 fp16|int8`. Per-call floor: `ane/build/anecall bench/ane/models/mlp_1.mlmodelc
  x add_0 1280 1` = 0.26 ms; MLP block 1336 rows 3.85 ms, 4010 rows 11.27 ms (9.3 TFLOPS).
- GPU at the ScreenSpot sizes (`bench/gpulock.sh bench/ane/vis_sizes.sh`) was not measured cleanly: the lock stayed
  with other agents. Phase 5 has the GPU at 3.8-4.9 s for 3.3k-token screenshots, vs the ANE's 26 s at 2040 tokens.

Why no stage wins:
1. The ANE and GPU really do run concurrently without slowing each other on compute-bound work (GPU tower +1.5%), so the
   ANE is extra compute, but only ~7.5-9 TFLOPS of fp16 GEMM and far less on attention: in the ViT, attention over
   4010 keys costs the ANE ~1.7 s of its 2.36 s; at 8170 keys the tower takes 26 s (GPU flash attention is ~linear in
   memory, the ANE materialises score chunks).
2. ANE math is fp16 end to end. The tower's fp16 error (5e-3-1.4e-2 rel L2) is 50-150x the gate, and even giving the
   ANE only 38% of the MLP rows (residual stream kept fp32) gives 4.4e-3. The GPU half-activation variant (2.5e-4) was
   already rejected.
3. Layers are sequential, so a single-image split needs a GPU->ANE->GPU handoff per layer (Core ML floor 0.26 ms/call plus
   a command-buffer wait), for <= ~12% ideal gain before handoffs, at 44x the parity budget.
4. Pipelining screenshot N+1 on the ANE while the GPU prefills/decodes N does not exist in an agent loop (N+1 is taken
   after action N). For independent images (batch eval, several agents) the ANE adds 1/2.37 s = 0.42 img/s next to the
   GPU's 1.51 img/s at 1280x800 (+28% vision throughput), at fp16 parity; at 2040+ tokens the ANE falls to 0.04 img/s.
5. Prefill: the dense layers would need a second (fp16, ~15 GB) copy of the fp8 weights, per-layer GPU<->ANE handoffs for
   88 layers per chunk, and fp16 activations next to a router that already fails the gate with fp16 input. The ANE's
   7.5 TFLOPS against the GPU's 15-30 caps the gain at a fraction of the dense-GEMM time; not attempted.

## Handshake (phase-6 vision/prefill agent)
No hook is requested and no phase-6 file was touched. If a future fp16-tolerant use appears (e.g. a batch screenshot
encoder), the proposed hook is one call in `vision_encode()` before the Metal path:
`if (nm5_ane_enabled()) { r = nm5_ane_vision(m, patches, x0, rows, cols, out); if (r > 0) return r; }` with the model
looked up as `bench/ane/models/vit_<rows>x<cols>_fp16_q512.mlmodelc` (inputs `patches` [1,768,1,npt], `x0` [1,1280,1,T]
fp16; output [1,4096,1,npt/4]). Phase-6: reply here if you want it anyway.
