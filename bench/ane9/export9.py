# Export the 9B FFN of each layer as a compiled Core ML model for the ANE.
# I/O: x (1,4096,1,T) f16 channel-major, y (1,4096,1,T) f16; the engine packs/unpacks on the GPU (ane_pack_x / ane_unpack_y).
import numpy as np, coremltools as ct, time, sys, os, shutil
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import ggufq2, ffn9
T = int(os.environ.get("T", "128")); OUT = sys.argv[1]; layers = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(32))
os.makedirs(OUT, exist_ok=True)
g = ggufq2.Gguf(ffn9.MP)
w = g.meta["prism.hadamard.sign_widths"]; v = g.meta["prism.hadamard.sign_values"]; off = 0
for wd in w:
    if wd == 12288: signs = np.array(v[off:off + wd], np.float32); break
    off += wd
print("signs", signs.shape, np.unique(signs), flush=True)
H = ffn9.sylvester(4096)
for L in layers:
    t0 = time.time()
    cg, sg = g.q2(f"blk.{L}.ffn_gate.weight"); cu, su = g.q2(f"blk.{L}.ffn_up.weight"); cd, sd = g.q2(f"blk.{L}.ffn_down.weight")
    cgu = np.concatenate([cg, cu]); sgu = np.concatenate([sg, su]).astype(np.float32); NF = cg.shape[0]
    B = np.concatenate([H * signs[b * 4096:(b + 1) * 4096][None, :] for b in range(NF // 4096)])
    bidx = (B > 0).astype(np.uint8).reshape(NF, 4096, 1, 1).astype(ffn9.U1)
    blut = np.array([-1 / 64, 1 / 64], np.float16).reshape(1, 1, 1, 1, 2, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 4096, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        xc = x
        gu = ffn9.sliced(xc, cgu, sgu)
        gt = mb.slice_by_size(x=gu, begin=[0, 0, 0, 0], size=[1, NF, 1, -1]); up = mb.slice_by_size(x=gu, begin=[0, NF, 0, 0], size=[1, NF, 1, -1])
        h = mb.mul(x=mb.real_div(x=gt, y=mb.add(x=mb.exp(x=mb.mul(x=gt, y=np.float16(-1))), y=np.float16(1))), y=up)
        c = mb.conv(x=h, weight=mb.constexpr_lut_to_dense(indices=bidx, lut=blut), groups=NF // 4096)
        y = ffn9.sliced(c, cd, sd.astype(np.float32))
        return mb.identity(x=y, name="y")
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    pkg = os.path.join(OUT, f"ffn_L{L}_T{T}.mlpackage"); dst = os.path.join(OUT, f"ffn_L{L}_T{T}.mlmodelc")
    m.save(pkg); shutil.rmtree(dst, ignore_errors=True); ct.models.utils.compile_model(pkg, dst); shutil.rmtree(pkg)
    if os.environ.get("CHECK"):
        mm = ct.models.CompiledMLModel(dst, compute_units=ct.ComputeUnit.CPU_AND_NE)
        x = (np.random.default_rng(L).standard_normal((1, 4096, 1, T)) * 0.5).astype(np.float16)
        o = mm.predict({"x": x})["y"]
        for _ in range(3): mm.predict({"x": x})
        n = 10; t1 = time.perf_counter()
        for _ in range(n): mm.predict({"x": x})
        dt = (time.perf_counter() - t1) / n * 1000
        ref = ffn9.reference(x.astype(np.float32).reshape(4096, T), dict(cgu=cgu, sgu=sgu, cd=cd, sd=sd, signs=signs, NF=NF))
        print(f"L{L}: {dt:.2f} ms rel_l2 {np.linalg.norm(o.astype(np.float32).reshape(4096,T)-ref)/np.linalg.norm(ref):.2e} dtype {o.dtype}", flush=True)
    print(f"L{L} exported in {time.time()-t0:.0f}s", flush=True)
