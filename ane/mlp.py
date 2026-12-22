# One ViT MLP block (LN -> fc1 -> gelu -> fc2 -> residual) as a Core ML package for per-call overhead tests.
# usage: python ane/mlp.py T   -> bench/ane/models/mlp_T.mlpackage (fp16 I/O [1,1280,1,T])
import os, sys
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

T = int(sys.argv[1]); C, M = 1280, 5120
rng = np.random.default_rng(0)
w1 = (rng.standard_normal((M, C, 1, 1)) / 36).astype(np.float16); w2 = (rng.standard_normal((C, M, 1, 1)) / 72).astype(np.float16)
g = np.ones(C, np.float16); b = np.zeros(C, np.float16)


@mb.program(input_specs=[mb.TensorSpec(shape=(1, C, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
def prog(x):
    h = mb.layer_norm(x=x, axes=[1], gamma=g, beta=b, epsilon=np.float16(1e-6))
    h = mb.gelu(x=mb.conv(x=h, weight=w1), mode="EXACT")
    return mb.add(x=x, y=mb.conv(x=h, weight=w2))


m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
               minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../bench/ane/models", f"mlp_{T}.mlpackage")
m.save(p); print("saved", p)
c = ct.models.utils.compile_model(p); print("compiled", c)
