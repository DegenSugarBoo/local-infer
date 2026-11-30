# How the engine got there

This is the short version of `progress.md`: the steps that mattered, in order, with the numbers that justified each one. Every speed claim was A/B tested back to back on the same fanless 16 GB M4 MacBook Air, and every change had to keep greedy output identical (token IDs compared against llama.cpp or against the previous build).

## The question

llama.cpp runs these models on a MacBook Air, but slowly. The starting question was simple: is that the hardware's limit, or the software's? Measuring it was the only way to know, so the work became a loop: measure the ceiling, find the gap, close it, measure again.

## Part 1: the 27B (iterations 0–16)

Bonsai 2.5 27B is a 64-layer hybrid (48 Gated DeltaNet linear-attention layers + 16 full-attention layers) with ternary weights stored as 2-bit codes plus per-128 FP16 scales, and a Hadamard rotation in front of each matrix.

**A clean Zig + Metal path.** One command buffer per token, runtime-compiled Metal. First result on the stock Q2 weights: 9.89 tok/s decode vs llama.cpp's 8.59.

**Lossless repack.** The GGUF layout is good for generic kernels, not for ours. All 401 ternary matrices are repacked once into `PQ2_vt8` (codes and scales laid out for vectorized, coalesced loads), verified bit for bit against the original, and cached as a `.zbonsai` file. Decode: 11.61 tok/s.

**Fused small kernels.** A three-barrier vectorized Walsh–Hadamard transform, fused RMSNorm, paired alpha/beta for the DeltaNet gates, FP16 recurrent state (half the state traffic, same output). Each kept only if it kept the golden token IDs.

**Speculative decoding with the model's own MTP head.** Bonsai ships a multi-token-prediction head. The engine drafts 1–3 tokens with it and verifies them in one batched pass, with DeltaNet state checkpoints so a rejected draft rolls back exactly. Depth 1: 12.4 → 20.1 tok/s at depth 0.

**Wider verification and prompt lookup.** For edit tasks, much of the output is copied from the prompt, so drafts from the prompt itself (lookup) are accepted in long runs. A specialized three-row attention verifier and deferred MTP bookkeeping took the 10K-context rename task from 8.0 (plain) to 16.1 tok/s, with all 176 output tokens identical.

**The t4r8 kernel.** One SIMD group owns 8 output rows of a weight tile, so each activation load serves 8 rows instead of 2. Bit-identical accumulation order. 2K-context decode: 32 → 35 tok/s.

**Adaptive verify width.** The MTP head also reports its probability for each draft. The probabilities turned out to be well calibrated (p ≥ 0.9 → ~97% accepted), so each round verifies the draft prefix that maximizes expected tokens per millisecond.

The 27B ended at roughly 2× llama.cpp on decode. Its prefill was limited by heat: the fanless chassis throttles after about two minutes of full load.

## Part 2: porting to the 9B (iterations 21–22)

Ternary Bonsai 2 9B is the same family at a third of the size: 32 layers (24 DeltaNet + 8 attention), a 4096-wide Hadamard block instead of 1024.

- Every 27B shape literal in the kernels became a macro from a compile-time prelude generated from the GGUF metadata. The 27B's macros equal the old literals, so the 27B stayed bit-exact.
- A new fused 4096-point Hadamard kernel.
- The 9B MTP head is extracted from a separate GGUF by HTTP range requests (`tools/mkmtp9.py`), so the 2.5 GB file never has to be downloaded.
- One bug: batched prefill diverged at layer 3. Bisecting with hidden-state dumps found a leftover 27B row stride in the attention prep kernel.

Result: output identical to llama.cpp (562/562 characters). Decode 41.5 tok/s plain and 72.8 with MTP (llama.cpp 31.9). Prefill was still behind: 160 vs 187.

## Part 3: catching llama.cpp on prefill (iterations 23–24)

**Measure the ceiling first.** A microbenchmark (`bench/mma`) put the f16 simdgroup matrix peak of this M4 at 3.5–3.6 TFLOPS. llama.cpp's pp512 is ≈2.6 TFLOPS effective, so there was room.

**Grid starvation.** `bench/mm9` timed every 9B matmul shape in isolation. At 64-row prefill chunks, the 4096-wide matmuls launched only 32 threadgroups: not enough to fill the GPU. 256-row chunks fixed it (2.05 → ~2.8 TFLOPS). Many other ideas lost and were reverted: 128-row tiles (register spills), double-buffered tiles, barrier-free variants, transposed products.

**f16 activations straight from device memory.** The Hadamard kernel writes an extra f16 copy of its output, and the matmul reads that directly, with a 64-deep K step. +6%, bit-exact. Prefill: 166 → 189, ahead of llama.cpp at 0, 4K and 8K context.

**Flash attention, rewritten.** At 16K context, attention dominated. `bench/fa9` showed the old kernel was latency-bound, not load-bound. The new one uses 64-key tiles, stages only K in threadgroup memory, reads V from device, and skips the output rescale when no row maximum moved. 16K attention: 71 → 38 ms. The KV caches are now padded to 64 rows and zero-filled so the extra rows read are always finite.

After this, the GPU was at ~85% of its matrix peak on the GEMMs. A large lead over llama.cpp was not available from the GPU alone.

## Part 4: the Neural Engine (iterations 19, 24–26)

The M4 has a Neural Engine that LLM runtimes mostly ignore. It is only reachable through Core ML, and Core ML decides what actually runs on it.

**First attempt: no-go.** The ANE's fast path needs one lookup table per tensor with per-row scales. Bonsai has per-128-column scales. Flattening them to per-row made a different model (36% of argmaxes changed), and the scales are not low-rank, so that could not be fixed by stacking passes. Requantizing was ruled out.

**The exact way in.** Split each FFN matrix into 128-column slices. Each slice is a per-tensor {-1, 0, +1} LUT conv times its per-row scale, which is exactly the original Q2_0 math. The Hadamard becomes a grouped conv with ±1/64 weights, signs folded in. Every op lands on the ANE.

Two traps:
- `mb.silu` (and `sigmoid`) on the ANE is a coarse approximation with 3.8% error. Writing SiLU as `x / (1 + exp(-x))` gives 4e-4.
- Transposes and fp32 casts inside the graph cost 3.2 ms per layer. The GPU now packs and unpacks the layout (`ane_pack_x` / `ane_unpack_y`), and the ANE graph is f16, channel-major, in and out.

**Co-processing.** In each 256-row prefill chunk, per layer, the GPU runs the FFN for rows 0–127 while the ANE runs rows 128–255, at the same time. The bridge is `src/ane_shim.m` (Core ML with caller-owned output buffers). Contention costs each side only 3–7%. Any ANE failure falls back to the GPU.

| pp512 | llama.cpp | GPU only | GPU + ANE |
|---|---:|---:|---:|
| empty context | 188 | 194 | **267** |
| 4K | 171 | 187 | **246** |
| 16K | 150 | 160 | **196** |

The ANE stays off during decode. Decode is memory-bandwidth-bound (~108 of ~120 GB/s), the ANE shares that bus, and in testing it slowed decode from 41 to 30 tok/s.

**What Core ML actually builds.** Dumping the compile pipeline showed each FFN layer becomes one ANE op with no CPU fallbacks. A sweep of every exact weight format put the best exact format within ~25% of what production slicing already does, using 4× the memory. The real 3.4× unlock needs per-row scales, i.e. a lossy requantization, so the exact path stays.

## What is left

- Decode is at 85–90% of memory bandwidth. More decode speed means fewer bytes per token or more tokens per weight read (better drafting), not faster kernels.
- MTP draft scheduling still uses the 27B's cost table; a 9B-specific one is the next easy win.
- A factored Hadamard on the ANE (two 64-wide transforms instead of a dense 4096 grouped conv) would cut those MACs 32×.
- On a fanless Air, sustained prefill is limited by heat. Active cooling under the chassis is the cheapest real gain.
