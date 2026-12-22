# Phase 4 (G): does the Apple Neural Engine add usable bandwidth/compute next to the GPU?
# Builds Core ML models of stacked GEMV layers (decode shape: 1 row) with fp16 / int8 / int4-palettized
# weights, compiles for CPU_AND_NE, checks op placement (MLComputePlan), times them alone, then runs them
# concurrently with the GPU stream benchmark (bench/membw/gpubw) and reports both rates.
# usage: .venv/bin/python anebench.py [build|alone|concurrent|plan] ...
import os, sys, time, threading, subprocess, json
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(D, "..", ".."))


def build(name, n_layers, N, K, rows, fmt):
    """y = W_L(...W_1 x): n_layers matmuls [N,K] (N == K so they chain). rows = batch (decode 1)."""
    rng = np.random.default_rng(0)
    Ws = [(rng.standard_normal((N, K)) * (1 / np.sqrt(K))).astype(np.float16) for _ in range(n_layers)]

    @mb.program(input_specs=[mb.TensorSpec(shape=(rows, K), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def prog(x):
        for W in Ws:
            x = mb.linear(x=x, weight=W)
        return x

    m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                   minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
    if fmt == "int8":
        from coremltools.optimize.coreml import OptimizationConfig, OpLinearQuantizerConfig, linear_quantize_weights
        m = linear_quantize_weights(m, OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")))
    elif fmt == "pal4":
        from coremltools.optimize.coreml import OptimizationConfig, OpPalettizerConfig, palettize_weights
        m = palettize_weights(m, OptimizationConfig(global_config=OpPalettizerConfig(mode="uniform", nbits=4, granularity="per_grouped_channel", group_size=16)))
    elif fmt == "int4":
        from coremltools.optimize.coreml import OptimizationConfig, OpLinearQuantizerConfig, linear_quantize_weights
        m = linear_quantize_weights(m, OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=32)))
    p = os.path.join(D, "models", name + ".mlpackage")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    m.save(p)
    return p


def wbytes(n_layers, N, K, fmt):
    b = {"fp16": 2, "int8": 1, "int4": 0.5, "pal4": 0.5}[fmt]
    return n_layers * N * K * b


def load(p, cu):
    return ct.models.MLModel(p, compute_units=cu)


def plan(p):
    from coremltools.models.compute_plan import MLComputePlan
    cm = ct.models.CompiledMLModel  # noqa
    comp = ct.models.utils.compile_model(p)
    cp = MLComputePlan.load_from_path(path=comp, compute_units=ct.ComputeUnit.CPU_AND_NE)
    prog = cp.model_structure.program
    devs = {}
    for fn in prog.functions.values():
        for op in fn.block.operations:
            u = cp.get_compute_device_usage_for_mlprogram_operation(op)
            if u is None:
                continue
            d = type(u.preferred_compute_device).__name__
            devs.setdefault(op.operator_name, {}).setdefault(d, 0)
            devs[op.operator_name][d] += 1
    return devs


def time_model(m, rows, K, secs=5.0, stop=None):
    x = {"x": np.random.default_rng(1).standard_normal((rows, K)).astype(np.float16)}
    for _ in range(3):
        m.predict(x)
    n, t0, best = 0, time.perf_counter(), 1e9
    while True:
        a = time.perf_counter(); m.predict(x); b = time.perf_counter()
        best = min(best, b - a); n += 1
        if (stop is not None and stop.is_set()) or (stop is None and b - t0 > secs):
            break
    return n, (time.perf_counter() - t0) / n, best


def gpubw(gib=8, iters=40):
    out = subprocess.run([os.path.join(ROOT, "bench/membw/gpubw"), str(gib), str(iters)], capture_output=True, text=True).stdout
    return out.strip()


if __name__ == "__main__":
    cmd = sys.argv[1]
    cfgs = [  # name, layers, N, K, fmt
        ("gemv_fp16", 16, 8192, 8192, "fp16"),    # 2.1 GB fp16
        ("gemv_int8", 16, 8192, 8192, "int8"),
        ("gemv_pal4", 16, 8192, 8192, "pal4"),
        ("gemv_int4", 16, 8192, 8192, "int4"),
        ("gemv4k_fp16", 64, 4096, 4096, "fp16"),  # 2.1 GB fp16 in 32 MB layers
    ]
    sel = sys.argv[2].split(",") if len(sys.argv) > 2 else [c[0] for c in cfgs]
    rows = int(os.environ.get("ROWS", "1"))
    cfgs = [c for c in cfgs if c[0] in sel]
    if cmd == "build":
        for name, L, N, K, fmt in cfgs:
            t = time.time(); p = build(name + f"_r{rows}", L, N, K, rows, fmt); print(name, "built", round(time.time() - t, 1), "s", p, flush=True)
    elif cmd == "plan":
        for name, L, N, K, fmt in cfgs:
            print(name, json.dumps(plan(os.path.join(D, "models", name + f"_r{rows}.mlpackage"))), flush=True)
    elif cmd == "alone":
        for name, L, N, K, fmt in cfgs:
            for cu in (ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_GPU):
                t = time.time(); m = load(os.path.join(D, "models", name + f"_r{rows}.mlpackage"), cu); lt = time.time() - t
                n, mean, best = time_model(m, rows, K)
                wb = wbytes(L, N, K, fmt)
                print(f"{name} rows={rows} {cu.name:11s} load {lt:6.1f}s  mean {mean*1e3:8.2f} ms best {best*1e3:8.2f} ms  "
                      f"weights {wb/1e9:.2f} GB -> {wb/best/1e9:7.1f} GB/s  {2*rows*L*N*K/best/1e12:6.2f} TFLOP/s", flush=True)
                del m
    elif cmd == "concurrent":
        name, L, N, K, fmt = cfgs[0]
        m = load(os.path.join(D, "models", name + f"_r{rows}.mlpackage"), ct.ComputeUnit.CPU_AND_NE)
        wb = wbytes(L, N, K, fmt)
        print("GPU alone:", gpubw(), flush=True)
        n, mean, best = time_model(m, rows, K, secs=8)
        print(f"ANE alone: {name} mean {mean*1e3:.2f} ms -> {wb/mean/1e9:.1f} GB/s weight stream", flush=True)
        stop = threading.Event(); res = {}
        th = threading.Thread(target=lambda: res.update(r=time_model(m, rows, K, stop=stop)))
        th.start(); time.sleep(1.0)
        g = gpubw(8, 60)
        stop.set(); th.join()
        n, mean, best = res["r"]
        print("GPU with ANE running:", g, flush=True)
        print(f"ANE with GPU running: mean {mean*1e3:.2f} ms -> {wb/mean/1e9:.1f} GB/s weight stream", flush=True)
