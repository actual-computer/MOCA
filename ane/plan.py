# Op placement + estimated cost of a Core ML package (MLComputePlan, public API).
# usage: python ane/plan.py PKG.mlpackage [ane|all]
import sys, collections
import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan

p = sys.argv[1]
cu = ct.ComputeUnit.CPU_AND_NE if (len(sys.argv) < 3 or sys.argv[2] == "ane") else ct.ComputeUnit.ALL
comp = ct.models.utils.compile_model(p)
cp = MLComputePlan.load_from_path(path=comp, compute_units=cu)
fn = cp.model_structure.program.functions["main"]
dev = collections.Counter(); cost = collections.defaultdict(float)
for op in fn.block.operations:
    u = cp.get_compute_device_usage_for_mlprogram_operation(op)
    d = type(u.preferred_compute_device).__name__ if u else "none"
    c = cp.get_estimated_cost_for_mlprogram_operation(op)
    dev[(op.operator_name, d)] += 1
    if c: cost[(op.operator_name, d)] += c.weight
for k, v in sorted(dev.items(), key=lambda kv: -cost[kv[0]]):
    print(f"{k[0]:24s} {k[1]:28s} n={v:5d} est_cost={cost[k]:.3f}")
