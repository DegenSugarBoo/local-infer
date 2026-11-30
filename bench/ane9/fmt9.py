# Exact formats for the 9B gate+up (24576 x 4096) on the ANE at T=128. Each variant is exact: W = t * s[n, k/128].
#   slice: 32 convs (per-tensor LUT {-1,0,1}) x per-(row,slice) scale (current production)
#   lutG<g>: one conv, a LUT per (row, group of g blocks) holding {0, +-s_b}: 2g+1 entries -> bits = ceil(log2(2g+1))
#   dense: fp16 weights (upper bound; 200 MB)
import numpy as np, coremltools as ct, time, sys, os
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
from collections import Counter
import ggufq2, ffn9
T = 128
g = ggufq2.Gguf(ffn9.MP); cg, sg = g.q2("blk.0.ffn_gate.weight"); cu, su = g.q2("blk.0.ffn_up.weight")
codes = np.concatenate([cg, cu]); sc = np.concatenate([sg, su]).astype(np.float16); N, K = codes.shape; NB = K // 128
tern = codes.astype(np.int8) - 1
Wref = (tern.astype(np.float32).reshape(N, NB, 128) * sc.astype(np.float32)[:, :, None]).reshape(N, K)
def dt(bits): return types.nptype_from_builtin(types.string_to_builtin(f"uint{bits}"))
def lut_weight(gb):
    ng = NB // gb; bits = next(b for b in (1, 2, 3, 4, 6, 8) if (1 << b) >= 2 * gb + 1); E = 1 << bits
    lut = np.zeros((N, ng, E), np.float16)
    bl = np.arange(gb)
    s3 = sc.reshape(N, ng, gb)
    lut[:, :, 1 + 2 * bl] = s3; lut[:, :, 2 + 2 * bl] = -s3
    blk = (np.arange(K) // 128) % gb  # local block within group
    idx = np.where(tern == 0, 0, 1 + 2 * blk[None, :] + (tern < 0)).astype(np.uint8)
    return mb.constexpr_lut_to_dense(indices=idx.reshape(N, K, 1, 1).astype(dt(bits)), lut=lut.reshape(N, ng, 1, 1, E, 1)), bits
VARS = sys.argv[1].split(",")
rng = np.random.default_rng(0); x = (rng.standard_normal((1, K, 1, T)) * 0.5).astype(np.float16)
ref = Wref @ x.astype(np.float32).reshape(K, T)
for v in VARS:
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        if v == "slice": y = ffn9.sliced(x, codes, sc.astype(np.float32))
        elif v == "rowfast":  # lossy reference: per-tensor LUT {-1,0,1} + per-row scale (the ANE fast path)
            w = mb.constexpr_lut_to_dense(indices=codes.reshape(N, K, 1, 1).astype(dt(2)), lut=np.array([-1, 0, 1, 0], np.float16).reshape(1, 1, 1, 1, 4, 1))
            y = mb.mul(x=mb.conv(x=x, weight=w), y=sc.astype(np.float32).mean(1).astype(np.float16).reshape(1, N, 1, 1))
        elif v == "dense": y = mb.conv(x=x, weight=(tern.astype(np.float16).reshape(N, NB, 128) * sc[:, :, None]).reshape(N, K, 1, 1))
        else: w, _ = lut_weight(int(v[4:])); y = mb.conv(x=x, weight=w)
        return mb.identity(x=y, name="y")
    t0 = time.time()
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    p = f"fmt_{v}.mlpackage"; m.save(p)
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
    print(f"{v:6s} {ms:7.2f} ms  {2*N*K*T/(ms/1e3)/1e12:5.2f} TFLOPS  rel {rel:.1e}  pkg {wsize:6.0f} MB  devs {dict(devs)}  (convert+load {tl:.0f}s)", flush=True)
    import shutil; shutil.rmtree(p)
