# Export 9B GDN (qkv+gate) and Attention (q+k+v) input projections as lut6_km Core ML models for the ANE.
# Run from repo root: PYTHONPATH=bench/ane9 .venv-ane/bin/python bench/ane9/export9_proj_fast.py models/bonsai2-9b/ane-lut6
import numpy as np, coremltools as ct, time, sys, os, shutil
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import ggufq2, ffn9

T = int(os.environ.get("T", "128")); OUT = sys.argv[1]
layers = list(range(32)) if len(sys.argv) < 3 or sys.argv[2] == "all" else [int(v) for v in sys.argv[2].split(",")]
os.makedirs(OUT, exist_ok=True)
g = ggufq2.Gguf(ffn9.MP)
def dt(name): return types.nptype_from_builtin(types.string_to_builtin(name))
BITS = 6; NPOS = (1 << (BITS - 1)) - 1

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
    mid = (c[1:] + c[:-1]) / 2; k = np.searchsorted(mid, np.abs(Wn)).astype(np.int32)
    idx = np.where(tern == 0, NPOS, np.where(Wn > 0, NPOS + 1 + k, NPOS - 1 - k)).astype(np.uint8)
    lv = np.zeros(1 << BITS, np.float16); lv[NPOS + 1:2 * NPOS + 1] = c; lv[:NPOS] = -c[::-1]
    wgt = mb.constexpr_lut_to_dense(indices=idx.reshape(N, K, 1, 1).astype(dt(f"uint{BITS}")), lut=lv.reshape(1, 1, 1, 1, 1 << BITS, 1))
    return mb.mul(x=mb.conv(x=x, weight=wgt), y=r16.reshape(1, N, 1, 1))

for L in layers:
    t0 = time.time()
    if f"blk.{L}.attn_qkv.weight" in g.infos:
        names = [f"blk.{L}.attn_qkv.weight", f"blk.{L}.attn_gate.weight"]
    else:
        names = [f"blk.{L}.attn_q.weight", f"blk.{L}.attn_k.weight", f"blk.{L}.attn_v.weight"]
    cs, ss = [], []
    for n in names: c, s = g.q2(n); cs.append(c); ss.append(s.astype(np.float32))
    codes = np.concatenate(cs); sc = np.concatenate(ss); N, K = codes.shape
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        return mb.identity(x=lut_proj(x, codes, sc), name="y")
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    pkg = os.path.join(OUT, f"proj_L{L}_T{T}.mlpackage"); dst = os.path.join(OUT, f"proj_L{L}_T{T}.mlmodelc")
    m.save(pkg); shutil.rmtree(dst, ignore_errors=True); ct.models.utils.compile_model(pkg, dst); shutil.rmtree(pkg)
    print(f"proj L{L} ({N}x{K}) exported in {time.time()-t0:.1f}s", flush=True)
