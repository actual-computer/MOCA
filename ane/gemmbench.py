# ANE dense-GEMM throughput at prefill shapes (T rows, channels-first 1x1 conv), public Core ML only.
# Shapes = one Mamba layer's in_proj (4096 -> 18560) + out_proj (8192 -> 4096), stacked NL times (weights distinct).
# usage: python ane/gemmbench.py T NL fp16|int8 [ane|gpu]
import os, sys, time
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

T, NL, wq = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
cu = {"ane": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU}[sys.argv[4] if len(sys.argv) > 4 else "ane"]
rng = np.random.default_rng(0)
Ws = []
for _ in range(NL):
    Ws.append((rng.standard_normal((18560, 4096, 1, 1)) / 64).astype(np.float16))
    Ws.append((rng.standard_normal((4096, 8192, 1, 1)) / 90).astype(np.float16))


@mb.program(input_specs=[mb.TensorSpec(shape=(1, 4096, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
def prog(x):
    for i in range(NL):
        h = mb.conv(x=x, weight=Ws[2 * i])
        h = mb.slice_by_index(x=h, begin=[0, 0, 0, 0], end=[1, 8192, 1, T])
        x = mb.conv(x=h, weight=Ws[2 * i + 1])
    return x


m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
               minimum_deployment_target=ct.target.macOS15, compute_units=cu)
if wq == "int8":
    from coremltools.optimize.coreml import OptimizationConfig, OpLinearQuantizerConfig, linear_quantize_weights
    m = linear_quantize_weights(m, OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel")))
p = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"gemm_{T}_{NL}_{wq}.mlpackage"); m.save(p)
m = ct.models.MLModel(p, compute_units=cu)
x = {"x": (rng.standard_normal((1, 4096, 1, T)) * 0.1).astype(np.float16)}
ts = []
for _ in range(5):
    t = time.time(); m.predict(x); ts.append(time.time() - t)
fl = 2.0 * T * NL * (4096 * 18560 + 8192 * 4096)
b = min(ts)
print(f"T={T} NL={NL} {wq} {sys.argv[4] if len(sys.argv) > 4 else 'ane'}: best {b * 1e3:.1f} ms  {fl / b / 1e12:.2f} TFLOPS  (all {[round(t * 1e3, 1) for t in ts]})")
