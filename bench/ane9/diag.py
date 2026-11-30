import numpy as np, coremltools as ct, sys
from collections import Counter
from coremltools.models.compute_plan import MLComputePlan
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import ffn9, ggufq2
T = 64
m = ct.models.MLModel("ffn9_L0_T256.mlpackage", compute_units=ct.ComputeUnit.CPU_AND_NE)
plan = MLComputePlan.load_from_path(path=m.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_AND_NE)
devs = Counter()
for op in plan.model_structure.program.functions["main"].block.operations:
    u = plan.get_compute_device_usage_for_mlprogram_operation(op)
    if u is not None: devs[(op.operator_name, type(u.preferred_compute_device).__name__)] += 1
print(devs)
# stage-wise precision: gate only, on ANE, T=64
g = ggufq2.Gguf(ffn9.MP); cg, sg = g.q2("blk.0.ffn_gate.weight"); sg = sg.astype(np.float32)
for name, chunk in [("sliced128", 128), ("sliced512", 512)]:
    if chunk != 128: continue
@mb.program(input_specs=[mb.TensorSpec(shape=(1, 4096, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
def prog(x): return mb.identity(x=ffn9.sliced(x, cg, sg), name="y")
mm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
rng = np.random.default_rng(0); x = (rng.standard_normal((1, 4096, 1, T)) * 0.5).astype(np.float16)
o = mm.predict({"x": x})["y"].astype(np.float32).reshape(-1, T)
Wt = ((cg.astype(np.float32) - 1).reshape(12288, 32, 128) * sg[:, :, None]).reshape(12288, 4096)
ref = Wt @ x.astype(np.float32).reshape(4096, T)
print("gate rel_l2", np.linalg.norm(o - ref) / np.linalg.norm(ref), "max|ref|", np.abs(ref).max(), "scale range", sg.min(), sg.max())
