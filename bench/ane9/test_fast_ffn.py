# Full 9B FFN layer on the ANE with fast (per-row-scale) weight formats vs the exact sliced production format.
# Run from repo root: PYTHONPATH=bench/ane9 .venv-ane/bin/python bench/ane9/test_fast_ffn.py [fmt,fmt] [T,T]   (fmt: slice, lut6_row, w8_row)
import numpy as np, coremltools as ct, time, sys, os, shutil, subprocess
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import ggufq2, ffn9

FMTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["slice", "lut6_row", "w8_row"]
TS = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [128, 192, 256]
L = int(os.environ.get("LAYER", "0")); OUT = os.environ.get("OUT", "/tmp/fast_ffn"); os.makedirs(OUT, exist_ok=True)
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

def proj(fmt, x, codes, sc):
    N, K = codes.shape
    sc = sc.astype(np.float32)
    if fmt == "slice": return ffn9.sliced(x, codes, sc)
    Wref = ((codes.astype(np.float32) - 1).reshape(N, K // 128, 128) * sc[:, :, None]).reshape(N, K)
    rmax = np.abs(sc).max(1)
    if fmt == "lut6_row":
        Lv = 63; r16 = rmax.astype(np.float16); rr = r16.astype(np.float32)
        idx = np.clip(np.rint((Wref / rr[:, None] + 1) / 2 * (Lv - 1)), 0, Lv - 1).astype(np.uint8)
        lv = np.zeros(64, np.float16); lv[:Lv] = np.linspace(-1, 1, Lv)
        wgt = mb.constexpr_lut_to_dense(indices=idx.reshape(N, K, 1, 1).astype(dt("uint6")), lut=lv.reshape(1, 1, 1, 1, 64, 1))
        return mb.mul(x=mb.conv(x=x, weight=wgt), y=r16.reshape(1, N, 1, 1))
    if fmt == "w8_row":
        step = (rmax / 127).astype(np.float32)
        q = np.clip(np.rint(Wref / step[:, None]), -127, 127).astype(np.int8)
        return mb.conv(x=x, weight=mb.constexpr_blockwise_shift_scale(data=q.reshape(N, K, 1, 1).astype(dt("int8")), scale=step.astype(np.float16).reshape(N, 1, 1, 1)))
    raise ValueError(fmt)

def build(fmt, T):
    B = np.concatenate([H * signs[b * 4096:(b + 1) * 4096][None, :] for b in range(NB4)])
    bidx = (B > 0).astype(np.uint8).reshape(NF, 4096, 1, 1).astype(ffn9.U1)
    blut = np.array([-1 / 64, 1 / 64], np.float16).reshape(1, 1, 1, 1, 2, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 4096, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        gu = proj(fmt, x, cgu, sgu)
        gt = mb.slice_by_size(x=gu, begin=[0, 0, 0, 0], size=[1, NF, 1, -1]); up = mb.slice_by_size(x=gu, begin=[0, NF, 0, 0], size=[1, NF, 1, -1])
        h = mb.mul(x=mb.real_div(x=gt, y=mb.add(x=mb.exp(x=mb.mul(x=gt, y=np.float16(-1))), y=np.float16(1))), y=up)
        c = mb.conv(x=h, weight=mb.constexpr_lut_to_dense(indices=bidx, lut=blut), groups=NB4)
        return mb.identity(x=proj(fmt, c, cd, sd), name="y")
    return ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)

rows = []
for T in TS:
    for fmt in FMTS:
        try:
            t0 = time.time(); m = build(fmt, T)
            pkg = os.path.join(OUT, f"{fmt}_T{T}.mlpackage"); dst = os.path.join(OUT, f"{fmt}_T{T}.mlmodelc")
            shutil.rmtree(pkg, ignore_errors=True); shutil.rmtree(dst, ignore_errors=True)
            m.save(pkg); ct.models.utils.compile_model(pkg, dst)
            mm = ct.models.CompiledMLModel(dst, compute_units=ct.ComputeUnit.CPU_AND_NE)
            x = (np.random.default_rng(L).standard_normal((1, 4096, 1, T)) * 0.5).astype(np.float16)
            o = mm.predict({"x": x})["y"]
            for _ in range(3): mm.predict({"x": x})
            n = 10; t1 = time.perf_counter()
            for _ in range(n): mm.predict({"x": x})
            dtm = (time.perf_counter() - t1) / n * 1000
            ref = ffn9.reference(x.astype(np.float32).reshape(4096, T), ref_pack)
            rel = np.linalg.norm(o.astype(np.float32).reshape(4096, T) - ref) / np.linalg.norm(ref)
            sz = int(subprocess.run(["du", "-sk", dst], capture_output=True, text=True).stdout.split()[0]) / 1024
            line = f"T={T:3d} {fmt:9s} {dtm:6.2f} ms  {2*3*4096*NF*T/(dtm/1e3)/1e12:5.2f} TFLOPS  {dtm/T*1000:6.1f} us/row  rel_l2 {rel:.2e}  mlmodelc {sz:5.0f} MB  ({time.time()-t0:.0f}s)"
        except Exception as e:
            line = f"T={T:3d} {fmt:9s} FAILED {type(e).__name__}: {str(e)[:160]}"
        print(line, flush=True); rows.append(line)
print("\n=== SUMMARY ==="); print("\n".join(rows))
