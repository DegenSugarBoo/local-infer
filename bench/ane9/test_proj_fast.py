# ANE microbench for GDN (qkv+gate) and Attention (q+k+v) input projections using lut6_km.
# Run from repo root: PYTHONPATH=bench/ane9 .venv-ane/bin/python bench/ane9/test_proj_fast.py
import numpy as np, coremltools as ct, time, os, shutil, subprocess
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
from collections import Counter
import ggufq2, ffn9

T = 128; OUT = "/tmp/proj_fast_test"; os.makedirs(OUT, exist_ok=True)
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
    return mb.mul(x=mb.conv(x=x, weight=wgt), y=r16.reshape(1, N, 1, 1)), Wref

def bench(tag, names):
    cs, ss = [], []
    for n in names: c, s = g.q2(n); cs.append(c); ss.append(s.astype(np.float32))
    codes = np.concatenate(cs); sc = np.concatenate(ss); N, K = codes.shape
    Wref_box = [None]
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        y, Wref = lut_proj(x, codes, sc); Wref_box[0] = Wref
        return mb.identity(x=y, name="y")
    t0 = time.time()
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    pkg = os.path.join(OUT, f"{tag}.mlpackage"); dst = os.path.join(OUT, f"{tag}.mlmodelc")
    shutil.rmtree(pkg, ignore_errors=True); shutil.rmtree(dst, ignore_errors=True)
    m.save(pkg); ct.models.utils.compile_model(pkg, dst)
    plan = MLComputePlan.load_from_path(path=dst, compute_units=ct.ComputeUnit.CPU_AND_NE)
    devs = Counter(type(plan.get_compute_device_usage_for_mlprogram_operation(op).preferred_compute_device).__name__[2:5]
                   for op in plan.model_structure.program.functions["main"].block.operations if plan.get_compute_device_usage_for_mlprogram_operation(op))
    mm = ct.models.CompiledMLModel(dst, compute_units=ct.ComputeUnit.CPU_AND_NE)
    x = (np.random.default_rng(1).standard_normal((1, K, 1, T)) * 0.5).astype(np.float16)
    o = mm.predict({"x": x})["y"]
    for _ in range(3): mm.predict({"x": x})
    n = 10; t1 = time.perf_counter()
    for _ in range(n): mm.predict({"x": x})
    dt_ms = (time.perf_counter() - t1) / n * 1000
    ref = Wref_box[0] @ x.astype(np.float32).reshape(K, T)
    rel = np.linalg.norm(o.astype(np.float32).reshape(N, T) - ref) / np.linalg.norm(ref)
    sz = int(subprocess.run(["du", "-sk", dst], capture_output=True, text=True).stdout.split()[0]) / 1024
    print(f"{tag:18s} N={N:5d} K={K} T={T}: {dt_ms:5.2f} ms  {2*N*K*T/(dt_ms/1e3)/1e12:5.2f} TFLOPS  rel_l2 {rel:.2e}  mlmodelc {sz:4.0f} MB  devs {dict(devs)} ({time.time()-t0:.0f}s)", flush=True)

bench("gdn_L0_lut6", ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"])
bench("attn_L3_lut6", ["blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight"])
