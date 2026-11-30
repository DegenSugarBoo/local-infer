import numpy as np, coremltools as ct, time, sys
m = ct.models.MLModel(sys.argv[1], compute_units=ct.ComputeUnit.CPU_AND_NE); T = int(sys.argv[3])
x = (np.random.default_rng(0).standard_normal((1, 4096, 1, T)) * 0.5).astype(np.float16)
for _ in range(3): m.predict({"x": x})
end = time.time() + float(sys.argv[2]); n = 0; t0 = time.perf_counter()
while time.time() < end: m.predict({"x": x}); n += 1
print(f"[ane] {n} iters, {(time.perf_counter()-t0)/n*1000:.2f} ms/iter", flush=True)
