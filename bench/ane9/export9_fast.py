# Export the 9B FFN of each layer as a compiled Core ML model for the ANE using the fast lut6_km format:
# k-means 6-bit per-tensor LUT (63 symmetric levels) + FP16 per-row max scale (NOT bit-exact with the sliced Q2_0 export).
# I/O identical to export9.py: x (1,4096,1,T) f16 channel-major, y (1,4096,1,T) f16.
# Run from repo root: PYTHONPATH=bench/ane9 .venv-ane/bin/python bench/ane9/export9_fast.py <out_dir> [0,1,2,3|all]
import numpy as np, coremltools as ct, time, sys, os, shutil
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import ggufq2, ffn9

T = int(os.environ.get("T", "128")); OUT = sys.argv[1]
layers = list(range(32)) if len(sys.argv) < 3 or sys.argv[2] == "all" else [int(v) for v in sys.argv[2].split(",")]
os.makedirs(OUT, exist_ok=True)
g = ggufq2.Gguf(ffn9.MP)
w = g.meta["prism.hadamard.sign_widths"]; v = g.meta["prism.hadamard.sign_values"]; off = 0
for wd in w:
    if wd == 12288: signs = np.array(v[off:off + wd], np.float32); break
    off += wd
H = ffn9.sylvester(4096)
def dt(name): return types.nptype_from_builtin(types.string_to_builtin(name))
BITS = 6; NPOS = (1 << (BITS - 1)) - 1   # 31 positive levels

def kmeans_pos(vals, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    s = vals if vals.size <= 3_000_000 else rng.choice(vals, 3_000_000, replace=False)
    c = np.quantile(s, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        mid = (c[1:] + c[:-1]) / 2; a = np.searchsorted(mid, s)
        cnt = np.bincount(a, minlength=k); sm = np.bincount(a, weights=s, minlength=k)
        c = np.where(cnt > 0, sm / np.maximum(cnt, 1), c); c.sort()
    return c.astype(np.float16).astype(np.float32)

def lut_proj(x, codes, sc):
    N, K = codes.shape; sc = sc.astype(np.float32)
    tern = codes.astype(np.int8) - 1
    Wref = (tern.astype(np.float32).reshape(N, K // 128, 128) * sc[:, :, None]).reshape(N, K)
    r16 = np.abs(sc).max(1).astype(np.float16); rr = r16.astype(np.float32)
    Wn = Wref / rr[:, None]
    c = kmeans_pos(np.abs(Wn[tern != 0]), NPOS)
    mid = (c[1:] + c[:-1]) / 2
    k = np.searchsorted(mid, np.abs(Wn)).astype(np.int32)
    idx = np.where(tern == 0, NPOS, np.where(Wn > 0, NPOS + 1 + k, NPOS - 1 - k)).astype(np.uint8)
    lv = np.zeros(1 << BITS, np.float16); lv[NPOS + 1:2 * NPOS + 1] = c; lv[:NPOS] = -c[::-1]
    wgt = mb.constexpr_lut_to_dense(indices=idx.reshape(N, K, 1, 1).astype(dt(f"uint{BITS}")), lut=lv.reshape(1, 1, 1, 1, 1 << BITS, 1))
    return mb.mul(x=mb.conv(x=x, weight=wgt), y=r16.reshape(1, N, 1, 1))

for L in layers:
    t0 = time.time()
    cg, sg = g.q2(f"blk.{L}.ffn_gate.weight"); cu, su = g.q2(f"blk.{L}.ffn_up.weight"); cd, sd = g.q2(f"blk.{L}.ffn_down.weight")
    cgu = np.concatenate([cg, cu]); sgu = np.concatenate([sg, su]).astype(np.float32); NF = cg.shape[0]; NB4 = NF // 4096
    B = np.concatenate([H * signs[b * 4096:(b + 1) * 4096][None, :] for b in range(NB4)])
    bidx = (B > 0).astype(np.uint8).reshape(NF, 4096, 1, 1).astype(ffn9.U1)
    blut = np.array([-1 / 64, 1 / 64], np.float16).reshape(1, 1, 1, 1, 2, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 4096, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        gu = lut_proj(x, cgu, sgu)
        gt = mb.slice_by_size(x=gu, begin=[0, 0, 0, 0], size=[1, NF, 1, -1]); up = mb.slice_by_size(x=gu, begin=[0, NF, 0, 0], size=[1, NF, 1, -1])
        h = mb.mul(x=mb.real_div(x=gt, y=mb.add(x=mb.exp(x=mb.mul(x=gt, y=np.float16(-1))), y=np.float16(1))), y=up)
        c = mb.conv(x=h, weight=mb.constexpr_lut_to_dense(indices=bidx, lut=blut), groups=NB4)
        return mb.identity(x=lut_proj(c, cd, sd.astype(np.float32)), name="y")
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    pkg = os.path.join(OUT, f"ffn_L{L}_T{T}.mlpackage"); dst = os.path.join(OUT, f"ffn_L{L}_T{T}.mlmodelc")
    m.save(pkg); shutil.rmtree(dst, ignore_errors=True); ct.models.utils.compile_model(pkg, dst); shutil.rmtree(pkg)
    if os.environ.get("CHECK"):
        mm = ct.models.CompiledMLModel(dst, compute_units=ct.ComputeUnit.CPU_AND_NE)
        x = (np.random.default_rng(L).standard_normal((1, 4096, 1, T)) * 0.5).astype(np.float16)
        o = mm.predict({"x": x})["y"]
        ref = ffn9.reference(x.astype(np.float32).reshape(4096, T), dict(cgu=cgu, sgu=sgu, cd=cd, sd=sd, signs=signs, NF=NF))
        print(f"L{L}: rel_l2 {np.linalg.norm(o.astype(np.float32).reshape(4096,T)-ref)/np.linalg.norm(ref):.2e}", flush=True)
    print(f"L{L} exported in {time.time()-t0:.0f}s", flush=True)
