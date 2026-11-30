import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import ffn9, ggufq2
T = 64; NF = 12288
rng = np.random.default_rng(0); signs = rng.choice([-1.0, 1.0], NF).astype(np.float32)
g = ggufq2.Gguf(ffn9.MP); cd, sd = g.q2("blk.0.ffn_down.weight"); sd = sd.astype(np.float32)
H = ffn9.sylvester(4096)
B = np.concatenate([H * signs[b*4096:(b+1)*4096][None, :] for b in range(3)])
bidx = (B > 0).astype(np.uint8).reshape(NF, 4096, 1, 1).astype(ffn9.U1)
blut = np.array([-1/64, 1/64], np.float16).reshape(1, 1, 1, 1, 2, 1)
@mb.program(input_specs=[mb.TensorSpec(shape=(1, NF, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
def prog(h):
    s = mb.silu(x=h, name="s")
    c = mb.conv(x=h, weight=mb.constexpr_lut_to_dense(indices=bidx, lut=blut), groups=3, name="c")
    y = mb.identity(x=ffn9.sliced(h, cd, sd), name="y")
    return s, c, y
mm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
h = (rng.standard_normal((1, NF, 1, T)) * 0.3).astype(np.float16); hf = h.astype(np.float32).reshape(NF, T)
o = mm.predict({"h": h})
def rel(a, b): return np.linalg.norm(a - b) / np.linalg.norm(b)
print("silu", rel(o["s"].astype(np.float32).reshape(NF, T), hf / (1 + np.exp(-hf))))
cref = np.concatenate([(H.astype(np.float32) * signs[b*4096:(b+1)*4096][None, :]) @ hf[b*4096:(b+1)*4096] / 64 for b in range(3)])
print("had", rel(o["c"].astype(np.float32).reshape(NF, T), cref))
Wt = ((cd.astype(np.float32) - 1).reshape(4096, 96, 128) * sd[:, :, None]).reshape(4096, NF)
print("down", rel(o["y"].astype(np.float32).reshape(4096, T), Wt @ hf))
