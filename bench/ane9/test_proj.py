# ANE microbench for the non-FFN prefill projections of the 9B (exact Q2_0, sliced per-tensor-LUT convs).
# Run from repo root: PYTHONPATH=bench/ane9 .venv-ane/bin/python bench/ane9/test_proj.py [T,...]
import numpy as np, coremltools as ct, time, sys, os, shutil, subprocess
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import ggufq2, ffn9

TS = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else [128]
OUT = os.environ.get("OUT", "/tmp/proj_test"); os.makedirs(OUT, exist_ok=True)
g = ggufq2.Gguf(ffn9.MP)

def load(names):
    cs, ss = [], []
    for n in names:
        c, s = g.q2(n); print(f"  {n}: codes {c.shape}", flush=True)
        cs.append(c); ss.append(s.astype(np.float32))
    return np.concatenate(cs), np.concatenate(ss)

def mm_ref(codes, sc, x):
    N, K = codes.shape
    Wt = ((codes.astype(np.float32) - 1).reshape(N, K // 128, 128) * sc.astype(np.float32)[:, :, None]).reshape(N, K)
    return Wt @ x

def run(tag, names, T):
    codes, sc = load(names); N, K = codes.shape
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        return mb.identity(x=ffn9.sliced(x, codes, sc), name="y")
    t0 = time.time()
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    pkg = os.path.join(OUT, f"{tag}_T{T}.mlpackage"); dst = os.path.join(OUT, f"{tag}_T{T}.mlmodelc")
    shutil.rmtree(pkg, ignore_errors=True); shutil.rmtree(dst, ignore_errors=True)
    m.save(pkg); ct.models.utils.compile_model(pkg, dst)
    mm = ct.models.CompiledMLModel(dst, compute_units=ct.ComputeUnit.CPU_AND_NE)
    x = (np.random.default_rng(1).standard_normal((1, K, 1, T)) * 0.5).astype(np.float16)
    o = mm.predict({"x": x})["y"]
    for _ in range(3): mm.predict({"x": x})
    n = 10; t1 = time.perf_counter()
    for _ in range(n): mm.predict({"x": x})
    dt = (time.perf_counter() - t1) / n * 1000
    ref = mm_ref(codes, sc, x.astype(np.float32).reshape(K, T))
    rel = np.linalg.norm(o.astype(np.float32).reshape(N, T) - ref) / np.linalg.norm(ref)
    tf = 2 * N * K * T / (dt / 1e3) / 1e12
    sz = subprocess.run(["du", "-sk", dst], capture_output=True, text=True).stdout.split()[0]
    print(f"{tag} T={T}: N={N} K={K} {dt:.2f} ms  {tf:.2f} TFLOPS  rel_l2 {rel:.2e}  mlmodelc {int(sz)/1024:.0f} MB  (convert+compile {time.time()-t0:.0f}s)", flush=True)
    return dt

for T in TS:
    gd = run("gdn_L0_qkv_gate", ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"], T)
    at = run("attn_L3_qkv", ["blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight"], T)
    print(f"T={T}: gdn {gd:.2f} ms/layer x24 + attn {at:.2f} ms/layer x8 = {gd*24+at*8:.0f} ms per {T}-row ANE chunk", flush=True)
