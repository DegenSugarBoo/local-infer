# Non-uniform (k-means) per-tensor LUT + per-row scale on the ANE: 4-bit and 6-bit, full 9B FFN layer.
# Run from repo root: PYTHONPATH=bench/ane9 .venv-ane/bin/python bench/ane9/test_lut4_opt.py [fmt,fmt] [T]   (fmt: slice, lut4_km, lut6_km, lut4_u, lut6_u)
import numpy as np, coremltools as ct, time, sys, os, shutil, subprocess
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
from collections import Counter
import ggufq2, ffn9

FMTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["slice", "lut4_km", "lut6_km", "lut4_u", "lut6_u"]
T = int(sys.argv[2]) if len(sys.argv) > 2 else 128
L = int(os.environ.get("LAYER", "0")); OUT = os.environ.get("OUT", "/tmp/lut4_opt"); os.makedirs(OUT, exist_ok=True)
g = ggufq2.Gguf(ffn9.MP)
w = g.meta["prism.hadamard.sign_widths"]; v = g.meta["prism.hadamard.sign_values"]; off = 0
for wd in w:
    if wd == 12288: signs = np.array(v[off:off + wd], np.float32); break
    off += wd
cg, sg = g.q2(f"blk.{L}.ffn_gate.weight"); cu, su = g.q2(f"blk.{L}.ffn_up.weight"); cd, sd = g.q2(f"blk.{L}.ffn_down.weight")
cgu = np.concatenate([cg, cu]); sgu = np.concatenate([sg, su]).astype(np.float32); NF = cg.shape[0]
H = ffn9.sylvester(4096); NB4 = NF // 4096
ref_pack = dict(cgu=cgu, sgu=sgu, cd=cd, sd=sd, signs=signs, NF=NF)
def dt(name): return types.nptype_from_builtin(types.string_to_builtin(name))

def kmeans_pos(vals, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    s = vals if vals.size <= 3_000_000 else rng.choice(vals, 3_000_000, replace=False)
    c = np.quantile(s, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        mid = (c[1:] + c[:-1]) / 2; a = np.searchsorted(mid, s)
        cnt = np.bincount(a, minlength=k); sm = np.bincount(a, weights=s, minlength=k)
        c = np.where(cnt > 0, sm / np.maximum(cnt, 1), c)
        c.sort()
    return c.astype(np.float16).astype(np.float32)

def lut_proj(fmt, x, codes, sc):
    N, K = codes.shape; bits = 4 if fmt.startswith("lut4") else 6; npos = (1 << (bits - 1)) - 1  # 7 or 31
    tern = codes.astype(np.int8) - 1
    Wref = (tern.astype(np.float32).reshape(N, K // 128, 128) * sc[:, :, None]).reshape(N, K)
    r16 = np.abs(sc).max(1).astype(np.float16); rr = r16.astype(np.float32)
    Wn = Wref / rr[:, None]
    if fmt.endswith("_km"):
        c = kmeans_pos(np.abs(Wn[tern != 0]), npos)
    else:                                               # uniform symmetric (levels k/npos)
        c = (np.arange(1, npos + 1) / npos).astype(np.float16).astype(np.float32)
    mid = (c[1:] + c[:-1]) / 2
    k = np.searchsorted(mid, np.abs(Wn)).astype(np.int32)  # 0..npos-1
    idx = np.where(tern == 0, npos, np.where(Wn > 0, npos + 1 + k, npos - 1 - k)).astype(np.uint8)
    lv = np.zeros(1 << bits, np.float16); lv[npos] = 0; lv[npos + 1:2 * npos + 1] = c; lv[:npos] = -c[::-1]
    deq = lv.astype(np.float32)[idx] * rr[:, None]
    qerr = np.linalg.norm(deq - Wref) / np.linalg.norm(Wref)
    print(f"    {fmt} [{N}x{K}] levels {np.round(c[:min(npos,8)], 3).tolist()}{'...' if npos > 8 else ''}  weight rel err {qerr:.3e}", flush=True)
    wgt = mb.constexpr_lut_to_dense(indices=idx.reshape(N, K, 1, 1).astype(dt(f"uint{bits}")), lut=lv.reshape(1, 1, 1, 1, 1 << bits, 1))
    return mb.mul(x=mb.conv(x=x, weight=wgt), y=r16.reshape(1, N, 1, 1))

def proj(fmt, x, codes, sc):
    return ffn9.sliced(x, codes, sc) if fmt == "slice" else lut_proj(fmt, x, codes, sc)

def build(fmt):
    B = np.concatenate([H * signs[b * 4096:(b + 1) * 4096][None, :] for b in range(NB4)])
    bidx = (B > 0).astype(np.uint8).reshape(NF, 4096, 1, 1).astype(ffn9.U1)
    blut = np.array([-1 / 64, 1 / 64], np.float16).reshape(1, 1, 1, 1, 2, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 4096, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        gu = proj(fmt, x, cgu, sgu)
        gt = mb.slice_by_size(x=gu, begin=[0, 0, 0, 0], size=[1, NF, 1, -1]); up = mb.slice_by_size(x=gu, begin=[0, NF, 0, 0], size=[1, NF, 1, -1])
        h = mb.mul(x=mb.real_div(x=gt, y=mb.add(x=mb.exp(x=mb.mul(x=gt, y=np.float16(-1))), y=np.float16(1))), y=up)
        c = mb.conv(x=h, weight=mb.constexpr_lut_to_dense(indices=bidx, lut=blut), groups=NB4)
        return mb.identity(x=proj(fmt, c, cd, sd.astype(np.float32)), name="y")
    return ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)

rows = []
for fmt in FMTS:
    try:
        t0 = time.time(); m = build(fmt)
        pkg = os.path.join(OUT, f"{fmt}_T{T}.mlpackage"); dst = os.path.join(OUT, f"{fmt}_T{T}.mlmodelc")
        shutil.rmtree(pkg, ignore_errors=True); shutil.rmtree(dst, ignore_errors=True)
        m.save(pkg); ct.models.utils.compile_model(pkg, dst)
        mm = ct.models.CompiledMLModel(dst, compute_units=ct.ComputeUnit.CPU_AND_NE)
        plan = MLComputePlan.load_from_path(path=dst, compute_units=ct.ComputeUnit.CPU_AND_NE)
        devs = Counter(type(plan.get_compute_device_usage_for_mlprogram_operation(op).preferred_compute_device).__name__[2:5]
                       for op in plan.model_structure.program.functions["main"].block.operations if plan.get_compute_device_usage_for_mlprogram_operation(op))
        x = (np.random.default_rng(L).standard_normal((1, 4096, 1, T)) * 0.5).astype(np.float16)
        o = mm.predict({"x": x})["y"]
        for _ in range(3): mm.predict({"x": x})
        n = 10; t1 = time.perf_counter()
        for _ in range(n): mm.predict({"x": x})
        dtm = (time.perf_counter() - t1) / n * 1000
        ref = ffn9.reference(x.astype(np.float32).reshape(4096, T), ref_pack)
        rel = np.linalg.norm(o.astype(np.float32).reshape(4096, T) - ref) / np.linalg.norm(ref)
        sz = int(subprocess.run(["du", "-sk", dst], capture_output=True, text=True).stdout.split()[0]) / 1024
        line = f"T={T} {fmt:8s} {dtm:6.2f} ms  {2*3*4096*NF*T/(dtm/1e3)/1e12:5.2f} TFLOPS  rel_l2 {rel:.2e}  mlmodelc {sz:5.0f} MB  devs {dict(devs)}  ({time.time()-t0:.0f}s)"
    except Exception as e:
        import traceback; traceback.print_exc(limit=3)
        line = f"T={T} {fmt:8s} FAILED {type(e).__name__}: {str(e)[:160]}"
    print(line, flush=True); rows.append(line)
print("\n=== SUMMARY ==="); print("\n".join(rows))
