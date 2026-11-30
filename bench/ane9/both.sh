cd "$(dirname "$0")/../.."
M=models/bonsai2-9b/Ternary-Bonsai-2-9B-Q2_0.gguf; PY=.venv-ane/bin/python; P=bench/ane9/ffn9_L0_T256.mlpackage
B="./zig-out/bin/local-infer -m $M -c 4096 --bench --bp 512 --bn 8 --reps 4 --no-residency-set"
echo "== gpu solo"; $B 2>&1 | grep "bench rep"
sleep 60; echo "== ane solo"; $PY bench/ane9/loop.py $P 15 256
sleep 60; echo "== both"; $PY bench/ane9/loop.py $P 25 256 & $B 2>&1 | grep "bench rep"; wait
