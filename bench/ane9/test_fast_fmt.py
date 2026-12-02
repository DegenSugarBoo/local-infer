# Sweep of fast ANE weight formats for the 9B gate+up (24576 x 4096) at T=128 on the M4 ANE.
# Exact-ternary formats (slice, w4_blk128, w8_blk128) vs lossy per-row-scale formats (rowfast_2b, lut4_row, lut6_row, w4_row, w8_row).
# Run from repo root: PYTHONPATH=bench/ane9 .venv-ane/bin/python bench/ane9/test_fast_fmt.py [variant,variant,...]
import numpy as np, coremltools as ct, time, sys, os, shutil, traceback
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
from collections import Counter
import ggufq2, ffn9

T = int(os.environ.get("T", "128")); LAYER = int(os.environ.get("LAYER", "0"))
g = ggufq2.Gguf(ffn9.MP)
cg, sg = g.q2(f"blk.{LAYER}.ffn_gate.weight"); cu, su = g.q2(f"blk.{LAYER}.ffn_up.weight")
codes = np.concatenate([cg, cu]); sc = np.concatenate([sg, su]).astype(np.float16); N, K = codes.shape; NB = K // 128
tern = codes.astype(np.int8) - 1
Wref = (tern.astype(np.float32).reshape(N, NB, 128) * sc.astype(np.float32)[:, :, None]).reshape(N, K)
rmax = np.abs(sc.astype(np.float32)).max(1)                 # per-row max block scale
print(f"N={N} K={K} T={T}  row scale max/min ratio: median {np.median(rmax / np.maximum(np.abs(sc.astype(np.float32)).min(1), 1e-9)):.2f}", flush=True)
def dt(name): return types.nptype_from_builtin(types.string_to_builtin(name))
def sym_lut_weight(bits, rowscale):
    L = (1 << bits) - 1                                     # odd number of symmetric levels incl. 0
    Wn = Wref / rowscale[:, None]
    idx = np.clip(np.rint((Wn + 1) / 2 * (L - 1)), 0, L - 1).astype(np.uint8)
    levels = np.zeros(1 << bits, np.float16); levels[:L] = np.linspace(-1, 1, L)
    return mb.constexpr_lut_to_dense(indices=idx.reshape(N, K, 1, 1).astype(dt(f"uint{bits}")), lut=levels.reshape(1, 1, 1, 1, 1 << bits, 1))
def blockwise_weight(bits, rowscale):
    qmax = (1 << (bits - 1)) - 1
    step = (rowscale / qmax).astype(np.float32)
    q = np.clip(np.rint(Wref / step[:, None]), -qmax, qmax).astype(np.int8)
    return mb.constexpr_blockwise_shift_scale(data=q.reshape(N, K, 1, 1).astype(dt(f"int{bits}")), scale=step.astype(np.float16).reshape(N, 1, 1, 1))
def exact_block_weight(bits):
    return mb.constexpr_blockwise_shift_scale(data=tern.reshape(N, K, 1, 1).astype(dt(f"int{bits}")), scale=sc.reshape(N, NB, 1, 1))

VARS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["slice", "rowfast_2b", "lut4_row", "lut6_row", "w4_row", "w8_row", "w4_blk128", "w8_blk128"]
rng = np.random.default_rng(0); x = (rng.standard_normal((1, K, 1, T)) * 0.5).astype(np.float16)
ref = Wref @ x.astype(np.float32).reshape(K, T)
results = []
for v in VARS:
    try:
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
        def prog(x):
            if v == "slice": y = ffn9.sliced(x, codes, sc.astype(np.float32))
            elif v == "rowfast_2b":
                w = mb.constexpr_lut_to_dense(indices=codes.reshape(N, K, 1, 1).astype(dt("uint2")), lut=np.array([-1, 0, 1, 0], np.float16).reshape(1, 1, 1, 1, 4, 1))
                y = mb.mul(x=mb.conv(x=x, weight=w), y=sc.astype(np.float32).mean(1).astype(np.float16).reshape(1, N, 1, 1))
            elif v in ("lut4_row", "lut6_row"):
                r = rmax.astype(np.float16)
                w = sym_lut_weight(4 if v == "lut4_row" else 6, r.astype(np.float32))
                y = mb.mul(x=mb.conv(x=x, weight=w), y=r.reshape(1, N, 1, 1))
            elif v in ("w4_row", "w8_row"): y = mb.conv(x=x, weight=blockwise_weight(4 if v == "w4_row" else 8, rmax))
            elif v in ("w4_blk128", "w8_blk128"): y = mb.conv(x=x, weight=exact_block_weight(4 if v == "w4_blk128" else 8))
            else: raise ValueError(v)
            return mb.identity(x=y, name="y")
        t0 = time.time()
        m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
        p = f"/tmp/fmt_{v}.mlpackage"; shutil.rmtree(p, ignore_errors=True); m.save(p)
        wsize = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs) / 1e6
        m = ct.models.MLModel(p, compute_units=ct.ComputeUnit.CPU_AND_NE); tl = time.time() - t0
        plan = MLComputePlan.load_from_path(path=m.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_AND_NE)
        devs = Counter(type(plan.get_compute_device_usage_for_mlprogram_operation(op).preferred_compute_device).__name__[2:5]
                       for op in plan.model_structure.program.functions["main"].block.operations if plan.get_compute_device_usage_for_mlprogram_operation(op))
        o = m.predict({"x": x})["y"]
        for _ in range(3): m.predict({"x": x})
        n = 10; t1 = time.perf_counter()
        for _ in range(n): m.predict({"x": x})
        ms = (time.perf_counter() - t1) / n * 1000
        rel = np.linalg.norm(o.astype(np.float32).reshape(N, T) - ref) / np.linalg.norm(ref)
        line = f"{v:11s} {ms:7.2f} ms  {2*N*K*T/(ms/1e3)/1e12:5.2f} TFLOPS  rel_l2 {rel:.2e}  pkg {wsize:6.0f} MB  devs {dict(devs)}  (convert+load {tl:.0f}s)"
        print(line, flush=True); results.append(line)
        shutil.rmtree(p, ignore_errors=True)
    except Exception as e:
        line = f"{v:11s} FAILED: {type(e).__name__}: {str(e)[:200]}"
        print(line, flush=True); results.append(line); traceback.print_exc(limit=2)
print("\n=== SUMMARY ==="); print("\n".join(results))
