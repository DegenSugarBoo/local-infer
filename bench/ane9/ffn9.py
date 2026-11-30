# Exact 9B FFN block on the ANE: in = xhad (1,4096,1,T) f16, out = W_down . Had4096blk(signs * silu(Wg x) * (Wu x)).
# Exact Q2_0: per-tensor LUT {-1,0,1} codes, one conv per 128-column slice, times the per-(row,slice) scale.
import numpy as np, coremltools as ct, time, sys, os
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import ggufq2
U2 = types.nptype_from_builtin(types.string_to_builtin("uint2"))
U1 = types.nptype_from_builtin(types.string_to_builtin("uint1"))
MP = "models/bonsai2-9b/Ternary-Bonsai-2-9B-Q2_0.gguf"
LUT3 = np.array([-1, 0, 1, 0], np.float16).reshape(1, 1, 1, 1, 4, 1)

def had(n):
    i = np.arange(n); return ((-1) ** np.array([[bin(a & b).count("1") for b in i] for a in i])).astype(np.int8) if n <= 64 else None
def sylvester(n):
    H = np.array([[1]], np.int8)
    while H.shape[0] < n: H = np.block([[H, H], [H, -H]])
    return H

def sliced(x, codes, sc, W=128):
    N, K = codes.shape; acc = None
    for s in range(K // W):
        xs = mb.slice_by_size(x=x, begin=[0, s * W, 0, 0], size=[1, W, 1, -1])
        w = mb.constexpr_lut_to_dense(indices=codes[:, s * W:(s + 1) * W].reshape(N, W, 1, 1).astype(U2), lut=LUT3)
        y = mb.mul(x=mb.conv(x=xs, weight=w), y=sc[:, s].astype(np.float16).reshape(1, N, 1, 1))
        acc = y if acc is None else mb.add(x=acc, y=y)
    return acc

def build(layer, T, signs, g=None):
    g = g or ggufq2.Gguf(MP)
    cg, sg = g.q2(f"blk.{layer}.ffn_gate.weight"); cu, su = g.q2(f"blk.{layer}.ffn_up.weight"); cd, sd = g.q2(f"blk.{layer}.ffn_down.weight")
    cgu = np.concatenate([cg, cu]); sgu = np.concatenate([sg, su]).astype(np.float32)
    NF = cg.shape[0]; HB = 4096; H = sylvester(HB)
    B = np.concatenate([H * signs[b * HB:(b + 1) * HB][None, :] for b in range(NF // HB)])  # (NF, HB): block b rows = H . diag(s_b)
    bidx = (B > 0).astype(np.uint8).reshape(NF, HB, 1, 1).astype(U1)
    blut = np.array([-1 / 64, 1 / 64], np.float16).reshape(1, 1, 1, 1, 2, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 4096, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        gu = sliced(x, cgu, sgu)
        gt = mb.slice_by_size(x=gu, begin=[0, 0, 0, 0], size=[1, NF, 1, -1])
        up = mb.slice_by_size(x=gu, begin=[0, NF, 0, 0], size=[1, NF, 1, -1])
        h = mb.mul(x=mb.real_div(x=gt, y=mb.add(x=mb.exp(x=mb.mul(x=gt, y=np.float16(-1))), y=np.float16(1))), y=up)  # mb.silu is a coarse approximation on the ANE
        c = mb.conv(x=h, weight=mb.constexpr_lut_to_dense(indices=bidx, lut=blut), groups=NF // HB)
        return mb.identity(x=sliced(c, cd, sd.astype(np.float32)), name="y")
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    ref = dict(cgu=cgu, sgu=sgu, cd=cd, sd=sd, signs=signs, NF=NF)
    return m, ref

def reference(x, r):
    def mm(codes, sc, v):
        N, K = codes.shape; Wt = ((codes.astype(np.float32) - 1).reshape(N, K // 128, 128) * sc.astype(np.float32)[:, :, None]).reshape(N, K)
        return Wt @ v
    NF = r["NF"]; gu = mm(r["cgu"], r["sgu"], x); g_, u_ = gu[:NF], gu[NF:]
    h = g_ / (1 + np.exp(-g_)) * u_ * r["signs"][:, None]
    H = sylvester(4096).astype(np.float32)
    c = np.concatenate([H @ h[b * 4096:(b + 1) * 4096] / 64 for b in range(NF // 4096)])
    return mm(r["cd"], r["sd"], c)

if __name__ == "__main__":
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    rng = np.random.default_rng(0); signs = rng.choice([-1.0, 1.0], 12288).astype(np.float32)
    t0 = time.time(); m, r = build(0, T, signs); print(f"convert {time.time()-t0:.0f}s", flush=True)
    p = f"ffn9_L0_T{T}.mlpackage"; m.save(p)
    t0 = time.time(); m = ct.models.MLModel(p, compute_units=ct.ComputeUnit.CPU_AND_NE); print(f"load {time.time()-t0:.1f}s", flush=True)
    x = (rng.standard_normal((1, 4096, 1, T)) * 0.5).astype(np.float16)
    out = m.predict({"x": x})["y"]
    for _ in range(3): m.predict({"x": x})
    n = 10; t0 = time.perf_counter()
    for _ in range(n): m.predict({"x": x})
    dt = (time.perf_counter() - t0) / n * 1000
    ref = reference(x.astype(np.float32).reshape(4096, T), r)
    o = out.astype(np.float32).reshape(4096, T)
    print(f"FFN T={T}: {dt:.2f} ms  ({2*3*4096*12288*T/(dt/1e3)/1e12:.2f} TFLOPS eff) rel_l2 {np.linalg.norm(o-ref)/np.linalg.norm(ref):.2e} max|ref| {np.abs(ref).max():.2f}", flush=True)
