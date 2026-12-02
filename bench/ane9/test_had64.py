# A/B: dense 4096-block Hadamard (grouped conv) vs factored H64 (x) H64 on the ANE, 9B FFN layer.
# Run from the repo root: PYTHONPATH=bench/ane9 .venv-ane/bin/python bench/ane9/test_had64.py [layer] [T,T,...]
import numpy as np, coremltools as ct, time, sys, os, shutil
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import ggufq2, ffn9

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
TS = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [128]
OUT = os.environ.get("OUT", "/tmp/had64_test")
os.makedirs(OUT, exist_ok=True)
g = ggufq2.Gguf(ffn9.MP)
w = g.meta["prism.hadamard.sign_widths"]; v = g.meta["prism.hadamard.sign_values"]; off = 0
for wd in w:
    if wd == 12288: signs = np.array(v[off:off + wd], np.float32); break
    off += wd
cg, sg = g.q2(f"blk.{L}.ffn_gate.weight"); cu, su = g.q2(f"blk.{L}.ffn_up.weight"); cd, sd = g.q2(f"blk.{L}.ffn_down.weight")
cgu = np.concatenate([cg, cu]); sgu = np.concatenate([sg, su]).astype(np.float32); NF = cg.shape[0]
H = ffn9.sylvester(4096)
H64 = (ffn9.sylvester(64).astype(np.float32) / 8.0).astype(np.float16)  # orthonormal: H64/8 (x) H64/8 = H4096/64
ref_pack = dict(cgu=cgu, sgu=sgu, cd=cd, sd=sd, signs=signs, NF=NF)
NB = NF // 4096

def silu_mul(gu):
    gt = mb.slice_by_size(x=gu, begin=[0, 0, 0, 0], size=[1, NF, 1, -1]); up = mb.slice_by_size(x=gu, begin=[0, NF, 0, 0], size=[1, NF, 1, -1])
    return mb.mul(x=mb.real_div(x=gt, y=mb.add(x=mb.exp(x=mb.mul(x=gt, y=np.float16(-1))), y=np.float16(1))), y=up)

def had_dense(h):
    B = np.concatenate([H * signs[b * 4096:(b + 1) * 4096][None, :] for b in range(NB)])
    bidx = (B > 0).astype(np.uint8).reshape(NF, 4096, 1, 1).astype(ffn9.U1)
    blut = np.array([-1 / 64, 1 / 64], np.float16).reshape(1, 1, 1, 1, 2, 1)
    return mb.conv(x=h, weight=mb.constexpr_lut_to_dense(indices=bidx, lut=blut), groups=NB)

def had_factored(h, T):
    hs = mb.mul(x=h, y=signs.astype(np.float16).reshape(1, NF, 1, 1))
    r = mb.reshape(x=hs, shape=[1, NB * 64, 64, T])            # channels = (blk, a), height = b
    a = mb.conv(x=r, weight=np.tile(H64, (NB, 1, 1)).reshape(NB * 64, 64, 1, 1), groups=NB)   # H over a, per block
    t = mb.transpose(x=a, perm=[0, 2, 1, 3])                    # (1, 64 b, NB*64, T)
    b = mb.conv(x=t, weight=H64.reshape(64, 64, 1, 1))          # H over b
    t2 = mb.transpose(x=b, perm=[0, 2, 1, 3])
    return mb.reshape(x=t2, shape=[1, NF, 1, T])

def build(T, factored):
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 4096, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        h = silu_mul(ffn9.sliced(x, cgu, sgu))
        c = had_factored(h, T) if factored else had_dense(h)
        return mb.identity(x=ffn9.sliced(c, cd, sd.astype(np.float32)), name="y")
    return ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)

def bench(m, T, tag):
    pkg = os.path.join(OUT, f"{tag}_T{T}.mlpackage"); dst = os.path.join(OUT, f"{tag}_T{T}.mlmodelc")
    shutil.rmtree(pkg, ignore_errors=True); shutil.rmtree(dst, ignore_errors=True)
    m.save(pkg); ct.models.utils.compile_model(pkg, dst)
    mm = ct.models.CompiledMLModel(dst, compute_units=ct.ComputeUnit.CPU_AND_NE)
    x = (np.random.default_rng(L).standard_normal((1, 4096, 1, T)) * 0.5).astype(np.float16)
    o = mm.predict({"x": x})["y"]
    for _ in range(3): mm.predict({"x": x})
    n = 10; t1 = time.perf_counter()
    for _ in range(n): mm.predict({"x": x})
    dt = (time.perf_counter() - t1) / n * 1000
    ref = ffn9.reference(x.astype(np.float32).reshape(4096, T), ref_pack)
    rel = np.linalg.norm(o.astype(np.float32).reshape(4096, T) - ref) / np.linalg.norm(ref)
    print(f"{tag} L{L} T={T}: {dt:.2f} ms  rel_l2 {rel:.2e}", flush=True)
    return dt, rel, dst

for T in TS:
    t0 = time.time(); md = build(T, False); print(f"dense convert {time.time()-t0:.0f}s", flush=True)
    d_dt, d_rel, _ = bench(md, T, "dense")
    t0 = time.time(); mf = build(T, True); print(f"factored convert {time.time()-t0:.0f}s", flush=True)
    f_dt, f_rel, dst = bench(mf, T, "factored")
    print(f"T={T}: dense {d_dt:.2f} ms -> factored {f_dt:.2f} ms (saves {d_dt-f_dt:.2f} ms/layer, rel_l2 {f_rel:.2e} vs {d_rel:.2e})", flush=True)
