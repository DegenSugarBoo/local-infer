import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
T = 64; NF = 12288
@mb.program(input_specs=[mb.TensorSpec(shape=(1, NF, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
def prog(h):
    a = mb.mul(x=h, y=mb.sigmoid(x=h), name="sig")
    b = mb.mul(x=h, y=mb.add(x=mb.mul(x=mb.tanh(x=mb.mul(x=h, y=np.float16(0.5))), y=np.float16(0.5)), y=np.float16(0.5)), name="tanh")
    c = mb.real_div(x=h, y=mb.add(x=mb.exp(x=mb.mul(x=h, y=np.float16(-1))), y=np.float16(1)), name="exp")
    return a, b, c
mm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
rng = np.random.default_rng(0)
for sc in [0.3, 2.0]:
    h = (rng.standard_normal((1, NF, 1, T)) * sc).astype(np.float16); hf = h.astype(np.float32)
    ref = hf / (1 + np.exp(-hf)); o = mm.predict({"h": h})
    print(sc, {k: f"{np.linalg.norm(o[k].astype(np.float32) - ref) / np.linalg.norm(ref):.1e}" for k in o})
