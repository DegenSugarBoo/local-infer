# Ternary Bonsai 2.5 27B — Zig + Metal progress

## Current scoreboard — Ternary Bonsai 2 9B (pi-bonsai default), 16 GB fanless M4 MacBook Air (as of 2026-12-02)

| Metric | llama.cpp | ours (exact) | ours (`lut6_km` ANE) | Source |
|---|---:|---:|---:|---|
| Prefill pp512 @ depth 0 | 188 | **267** (GPU+ANE; 194 GPU-only) | **458.4** (512-chunk, 128 GPU / 384 ANE, FFN+Proj) | Iter 25, 28 |
| Prefill pp512 @ depth 4096 | 171 | **246** | **382.6** | Iter 25, 28 |
| Prefill pp512 @ depth 16384 | 150 | **196** | **285.6** | Iter 25, 28 |
| Decode, short chat | 31.9 (tg64) | 41.5 plain, **72.8** MTP d3 | same | Iter 22 |
| Decode, edit task (copy-heavy) | — | **109.5** MTP | same | Iter 22 |
| Decode at 10K context | — | **89.5** MTP | same | Iter 22 |
| Context | — | **64K** (pi compacts at ~53K) | **64K** | Iter 25, 27 |

Efficiency: GPU prefill runs at ~80% of the measured f16 MMA peak (~3.55 TFLOPS); decode reaches ~85–90% of memory bandwidth.

Agent end to end (pi-bonsai -p, 9B, Iter 27):

| Task | Result | Time |
|---|---|---:|
| Fix a planted bug and run the test (thinking off) | fixed, 6 tool calls | 33 s |
| Same task, thinking on (the default now) | fixed, 9 tool calls | 45 s |
| Repo question with file:line answer | grep + 3 reads, correct | 22 s |
| Web question (Zig 0.15 stdout) | 1 search, 0 fetches, correct with 3 citations | 23 s |

The 27B's best result is below.


## Best measured decode at 10K context

**16.08 tok/s median at 10,022 actual prompt tokens** on the 16 GiB M4 MacBook Air. Depth-2 MTP with specialized three-row attention reached **16.29 tok/s peak** in the paired A/B/B/A test. All 176 generated token IDs matched plain Bonsai, and 116/116 drafts were accepted in each arm.

| Real 10,022-token rename prompt | Decode tok/s | Prefill |
|---|---:|---:|
| Historical plain Bonsai | 8.00 | 314.10 s |
| Historical depth-2 MTP, generic verifier | 15.18 | 278.14 s |
| A/B/B/A generic verifier, median of two | 13.75 | Shared prefill |
| **A/B/B/A specialized verifier, median of two** | **16.08** | Shared prefill |
| Installed ReleaseFast build, separate run | 15.20 | 319.12 s |

The controlled improvement was **16.9%**. Both A/B arms used one prefill and restored recurrent state and MTP hidden vectors between runs. The explicit Metal residency set was disabled. System-wide swapouts grew 164.7 MiB in the paired campaign and 303.2 MiB in the standalone installed-build run. Decode rates count the 175 tokens after the first token and exclude prefill.

**Target** — 40 tok/s at 10K with the same Bonsai weights and exact greedy output. The tuned A/B arms averaged **166 ms verifying + 19 ms drafting** for three committed tokens per round. At that yield, the full round budget is **75 ms**. The main remaining lever is committing more tokens per verifier pass while reusing weight reads.

## Setup and reproduction

- M4 MacBook Air with 16 GiB unified memory. macOS 15.8.1 (24H32), Low Power Mode off. Metal recommended working set was 10,922.67 MiB.
- Model `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, 64 layers (48 GDN + 16 full attention). Stock `Q2_0` GGUF is 7.67 GB. Lossless `PQ2_0-vt8` cache is 6.80 GB, with about 463 MB of auxiliary tensors and a 239 MB MTP sidecar.
- Zig 0.17.1 with runtime Metal compilation. Stock reference is llama.cpp v1.0.0 b12359 (`b1b770d90`), full GPU offload and flash attention. Greedy parity uses exact `GEN_IDS`.
- Iteration 13 selects the static attention pipeline for exactly three verifier rows. The installed binary matched the measured ReleaseFast binary byte-for-byte. `zig build test` passed, and MTP depths 1–3 each matched the first 24 saved plain IDs on the 262-token edit fixture.

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/local-infer -f /tmp/local-infer-10k/edit.txt -c 10272 -n 176 \
  --mtp-drafts 2 --mtp-profile --no-residency-set --ids
```

- Real-prompt reference and fixtures are in `/tmp/local-infer-10k`. The paired test, installed-build run, and projection screens are in `/tmp/local-infer-verifier`. Earlier 10K runs are in `/tmp/local-infer-10k-rerun`.
- `--mtp-profile` reports draft and verify GPU/wall time, accepted-prefix counts, and rollback/decision time after decode. Its round counters exclude the first prefill token and any single-token tail.
- A synthetic depth screen uses `--bench --bd 10000 --bp 8 --bn 128 --reps 3 --mtp-drafts 2 --mtp-profile`. Synthetic depth and verifier rows/s have their own baselines.

## Iteration 16 — 35 tok/s at 2K

Same setup as Iteration 15 (`--mtp-drafts 3 --hybrid 3`, 128 tokens of `edit.short.txt`, `-c 2048`). Every run matched plain decode (md5 of the `GEN_IDS:` line `da8d92cb430b5799085bca1d0ef141c9`). Each change was A/B'd back to back.

| Change (cumulative) | Decode tok/s | GPU ms/tok |
|---|---:|---:|
| Start of iteration | 31.3–32.6 | 30.4–31.3 |
| Deferred MTP upkeep (see below) | 32.35, 32.34 | 30.6 |
| `mul_mv_t4r8_pq2_vt8_f16` for down + 10240-wide only | 33.50, 33.59 (off: 32.48, 32.33) | 29.4 |
| `mul_mv_t4r8_pq2_vt8_f16` for every 4-row shape (default now) | **34.92, 35.04, 34.97** | 28.3 |

**Deferred MTP upkeep.** Lookup rounds no longer run the MTP layer at all. They copy the verifier hidden states and tokens into `pend_h`/`pend_toks` (up to 48 positions). The next MTP-drafted round, or a full buffer, records them in the MTP K/V cache in one batched pass. MTP drafting time per run went from 144 ms to ~50 ms. Output can't change, because every token is still verified.

**t4r8 kernel** (ported to `kernels_mvp.metal`):
- One simdgroup owns all 8 rows of a weight tile, with a threadgroup of 32×1 and a grid of (N+7)/8.
- It loads each activation uint4 once per 8 output rows instead of once per 2.
- Decode and per-output accumulation order are the same as t4, so results are bit-identical.
- `LOCAL_INFER_NO_T4R8=1` switches back to t4 for A/B.
- Microbench, µs: down 348 vs 405; gate/up 341–385 vs 361–414; 10240×5120 205 vs 217.
- A 4-rows-per-simdgroup variant (`t4r4`) was not faster.

**Tried and dropped:**
- **5-row lookup verify.** The crash was the GDN state arrays sized `[4]`, now `[5]`. It works but is slower: 29.8 vs 31.3 tok/s. The 5-row kernel costs the same per row as 4 rows (more on down), and the extra GDN slot costs more than it saves. The code stays behind `--mtp-drafts 4`.
- **Split-K down kernels** (`bench/lut/t4k.metal`, 2–16 simdgroups over K): all slower than t4, and more splitting was slower still.
- **RMSNorm + Hadamard fusion.** Skipping those stages entirely saves 0 ms in the 4-row profile, so a fusion can't help.

**Profile at real depth** (`--vbench --bd 330`, before t4r8): a 4-row pass is 119 ms. Gate+up 46.8, down 25.1, GDN projections 23.0, attention projections 5.5, GDN core 4.7, LM head 3.3, ~10 other. Weight multiplies are ~90% and scale linearly with rows, so the pass is limited by arithmetic.

**Next:** apply the same 8-rows-per-simdgroup layout to the 3-row (MTP rounds) and 2-row kernels, and to the 1-row decode for prefill tails.

## Iteration 15 — 2K decode toward 35 tok/s

Prompt `edit.short.txt`, `-c 2048 -n 128`, full model, `--no-residency-set`. Every row below gave the same GEN_IDS as plain decode (md5 of the `GEN_IDS:` line `da8d92cb430b5799085bca1d0ef141c9`). The fanless Air varies about ±3% run to run.

| Change (cumulative) | Decode tok/s |
|---|---:|
| MTP-2 | 27.34 |
| `--hybrid 2` (prompt lookup, MTP on miss) | 30.47 |
| `--mtp-drafts 3 --hybrid 3` | 30.85 |
| Shift-free 2-bit decode in t3/t4 kernels (mask + magic-number OR, no shifts) | 32.22 |
| Static 4-row split attention (`attn_gqa_split_kv_t4`) | 31.89 (noise) |
| Lookup rounds update only the MTP layer's K/V (`stepMtpUpkeep`), no draft head | **33.53** (29.5 ms/tok GPU) |
| Weight/scale prefetch in t4 | 31.9–32.9 (unclear; thermal) |
| Same build, re-check at session end | 32.59 |

### Where a 4-row verify pass goes (`--vbench`, depth 2,000, ms saved by skipping each stage)

| Stage | W4 (115.7 ms) | W3 (93.0 ms) | Ideal at 104 GB/s |
|---|---:|---:|---:|
| GDN projections | 21.3 | 18.1 | 14 |
| FFN gate+up | 40.5 | 36.5 | 29 |
| FFN down | 23.5 | 11.5 | 14.6 |
| Attention projections | 3.5 | 6.3 | 4.3 |
| LM head | 3.9 | — | 3.2 |
| Attention core | 2.6 | — | — |
| GDN core | 4.5 | 0.8 | — |
| Unaccounted (small kernels, gaps) | ~17 | — | — |

MTP draft chain: 6.1 ms for 1 draft, 20.2 ms for 3.

### t4 kernel is ALU-bound at ~2 TFLOPS (`bench/lut`, µs)

| Shape | t4 | t4b | t4p (prefetch) | t4s (staged x) | t5 (per row) |
|---|---:|---:|---:|---:|---:|
| gate/up 17408×5120 | 360 | 350 | 340 | 441 | 88.6 (t4: 89.9) |
| down 5120×17408 | 399 | 387 | 407 | 441 | 138 (t4: 112) |
| 10240×5120 | 219 | 209 | 204 | 260 | 52.9 (t4: 58.2) |

Per row, the 5-row kernel costs the same as t4 (worse on down), so a 5-row verify can only save the fixed per-pass overhead: an estimated 3–4%.

### 5-row lookup verify (in progress, not working yet)

- Added: `mul_mv_t5_pq2_vt8_f16`, `attn_gqa_split_kv_t5`, a 4th GDN checkpoint buffer (conv buffer 8, SSM buffer 11), `n_mtp_slots` up to 5, and `--mtp-drafts 4`. Depth 4 needs `--hybrid 1..3`, which keeps MTP-drafted rounds at depth ≤3.
- `--mtp-drafts 4 --hybrid 3` segfaults right after load (ReleaseFast, no trace). Next: a Debug build to find the overflowing buffer. The suspects are things sized for 4 rows: `p_toks`/hidden scratch, argmax buffers, and the MTP upkeep with m = 5.
- The default 4-row path is unaffected (32.59 tok/s, same IDs).
- Backups from before this work: `.backup/pre-vbench/*.pre-t5`.

### Path to 35

1. Fix the 5-row crash and measure it; about +3–4% if it works (→ ~34.5).
2. Fuse norm + Hadamard and the small kernels in the verify path; part of the ~17 ms unaccounted.
3. Down projection at 5 rows: use t4 plus a 1-row mv instead of t5 (estimated 573 vs 663 µs).

## Iteration 14 — 2K context: hybrid drafting, prompt cache, safe testing

All full-model numbers use the 262-token `edit.short.txt` fixture with `-c 2048 --no-residency-set`. Peak extra wired memory was 7.2–7.8 GB and swap delta 0 MB in every run.

| Mode, 128 generated tokens | Decode tok/s | GEN_IDS vs plain |
|---|---:|---|
| Plain | 13.61 | Reference (md5 `da8d92cb…`) |
| MTP depth 2 (`--mtp-drafts 2`) | 27.34 | Identical, 84/84 drafts accepted |
| **Hybrid (`--mtp-drafts 3 --hybrid 2`)** | **30.47** | Identical, 90/93 lookup drafts accepted over 31 rounds |
| Lookup width 8 + `--lut-ffn`, 32 tokens | 21.31 | Identical, 6.0 tokens per pass at 229.5 ms/pass |

- **Hybrid drafting (`--hybrid D`)**: each round tries prompt lookup first (longest matching suffix n-gram, 3+ tokens). On a hit, the next `--mtp-drafts` tokens go into the existing 3–4 row MTP verifier. On a miss, MTP drafts at depth D. Lookup rounds still run one MTP step so the MTP layer's KV cache records the accepted tokens. Only this one code-editing prompt has been tested; not yet the default.
- **Prompt-state cache (`--state-cache DIR`)**: snapshots the 16 attention KV caches, 48 GDN states and MTP state after `len-1` prompt tokens. At 2K: 97 MB snapshot saved in 27 ms, restored in 38 ms, logits and MTP hidden max diff 0 (`STATE_CACHE_CHECK`). Time to first token 5.6 s → 0.37 s on a repeated prompt.
- **Flash prefill attention** (default; `--attn 1` selects the old kernel, `--attn-compare` runs both): max error vs old about 1e-4 relative. In a 4-layer slice, a 64-token chunk took 101 → 85 ms at depth 4,096 and 141 → 98 ms at depth 10,000. No difference at 262 tokens.
- **8-row lookup verifier** (`--lookup-width 8`, `--lut-ffn`): ternary lookup-table kernels for the FFN projections at 5–8 rows. Fixed `attn_gqa_split_kv_tN`, which ignored grid z for more than 4 rows (logit errors up to 2.3).
- Merged-build 2K checks: MTP, `--attn 1`, `--attn-compare` and state-cache cold/warm all gave identical 32-token GEN_IDS (md5 `14e84a6d…`), and the state-cache warm run showed logits diff 0. Prefill was 46.5–49.8 tok/s.

### Time to first token (full model, `--mtp-drafts 3 --hybrid 2 --state-cache`)

Prompts are the first ~1K / ~2K tokens of `edit.txt`. TTFT = model load (0.19–0.23 s) + prefill; cold prefill runs at a flat 49–50 tok/s (~20 ms/token).

| Prompt tokens | Cold TTFT | Warm TTFT (prompt cache) | Snapshot |
|---:|---:|---:|---:|
| 262 | 5.5 s | 0.6 s | 97 MB |
| 990 | 20.4 s | 0.75 s | 145 MB |
| 1,999 | 40.5 s | 0.74 s | 212 MB |

The warm last-token pass takes ~0.5 s rather than ~75 ms, most likely because the first GPU pass faults the memory-mapped weights in. That is unconfirmed.

### GPU arithmetic peak (`bench/mma/mma_bench`, register-resident loops, best of 5)

| Kernel | TFLOPS |
|---|---:|
| Scalar FMA float4 / half4 | 3.51 / 3.65 |
| simdgroup 8×8 MMA float / half / half-in float-acc | 3.68 / 3.70 / 3.45 |
| Same MMA with A/B tiles loaded from threadgroup memory | 3.19 / 3.51 / 3.49 |

- Half precision gives no throughput gain on this M4: everything tops out at about 3.5–3.7 TFLOPS, below the 4.3 FP32 / 8.5 FP16 spec-sheet figures. An earlier run reported 14 TFLOPS because three of the four accumulators were dead code; the table is after that fix.
- Consequence: an 8-row FMA verify pass has a floor of about 125–135 ms (432 GFLOP at 3.2–3.5 TFLOPS), against 248 ms today; prefill (~2.7 TFLOPS achieved) has at most ~1.2–1.3x left.

### Weight entropy and 8-row kernel headroom

- Ternary codes in the PQ2-vt8 cache (25.6G weights, `bench/entropy/entropy`): −1 33.62%, 0 32.76%, +1 33.62%, per-matrix zero fraction 32.6–32.8%. Order-0 entropy is 1.5849 bits and adjacent pairs add nothing, so entropy coding gains nothing over base-3 packing: about 1.71 bpw with scales is the floor, versus 1.725 bpw for 5 trits/byte and 2.125 bpw today.
- Per-shape microbench (`bench/lut/bench --nk N K`), µs, single-row matrix-vector at M=1 vs best kernel at M=8:

| Shape N×K | M=1 mv | M=8 mm_bm8 | M=8 best lookup-table |
|---|---:|---:|---:|
| 17408×5120 (FFN gate, up) | 240 | 864 | 577 |
| 5120×17408 (FFN down) | 231 | 1,109 | 777 |
| 10240×5120 (GDN qkv) | 159 | 511 | 353 |
| 6144×5120 (GDN gate) | 109 | 330 | 324 |
| 5120×6144 (GDN out, attn out) | 127 | 353 | 278 |
| 12288×5120 (attn q) | 187 | 636 | 485 |
| 1024×5120 (attn k, v) | 73 | 140 | 158 |

- The best lookup-table kernels run 8 rows at 2.2–3.4x the single-row cost, about 1.7–2.5 TFLOPS-equivalent, below the 3.5 TFLOPS FMA peak. Using the best one on every projection projects to about 233 ms for the 8-row pass, versus 248 ms: no big jump without a fundamentally faster lookup-table design.
- `--mtp-drafts 3 --hybrid 3` (MTP depth 3 in non-lookup rounds): 30.85 tok/s, 95/95 drafts accepted, identical 128-token GEN_IDS — within noise of `--hybrid 2` (30.47).

### Where the 8-row pass goes (`--vbench`, full model, synthetic depth 2,000, `--lookup-width 8 --lut-ffn`)

`--vbench` times `stepPrefillBatch` per width, and with stage groups skipped through `model.prof_skip`; output is garbage when a group is skipped. Medians of 7 reps:

| Width | 1 | 2 | 3 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Batched pass, ms | 234.2 | 241.3 | 247.7 | 257.0 | 248.1 |

| Skipped at width 8 | ms saved |
|---|---:|
| FFN (lookup-table kernels) | 132.5 |
| GDN projections | 51.7 |
| Attention core | 19.3 |
| Attention projections | 16.8 |
| Output head | 11.5 |
| GDN core | 3.0 |
| Remaining (norms, Hadamard, embed, argmax) | ~13 |

- The batched path costs the same for 1 and 8 rows (8-row matrix tiles), versus 72.8 ms for a single-token step. It suits 5–8 rows only.
- Moving the remaining projections onto lookup-table kernels would save about 25 ms. At 8 rows, FMA compute sets a floor of about 170 ms (432 GFLOP at ~2.5 TFLOPS). The 3–4 row verifier (`mul_mv_t3/t4`) costs close to a single step, so 4 rows with high acceptance is the better operating point. That is why the hybrid uses it.
- Microbench, gate/up shape N=17408 K=5120: `mv` M=1 329 µs, `t3` 291 µs, `mm_bm8` M=8 865 µs, lookup-table M=8 492 µs. Down shape at M=8: 1,211 → 830 µs. A 1.75 bpw base-3 packing (`bench/lut/q16`) was slower than PQ2-vt8 and is on hold.
- Correction: an earlier 43.6 ms "decode attention" figure was a profiler staging artifact; real attention cost is about 14 ms per pass at 10K.

### Testing on 16 GB without hangs

- Several concurrent full-model runs hung the machine once. Everything that touches the GPU now goes through `bench/run_safe.sh`: one global lock, memory pre-check, and a watchdog that kills on swap growth >256 MB, critical pressure or timeout. Full-model runs need `ALLOW_FULL_MODEL=1`. See `bench/TESTING.md`.
- `LOCAL_INFER_LAYERS=N` (or `run_safe.sh --layers N`, N ≤ 8) loads only the first N layers: about 1 GB, deterministic, but its output IDs are degenerate (mostly 220), so compare logits. The slice does not load the MTP head; MTP and hybrid changes need a full-model check.
- Pass multi-word flags as separate arguments: in zsh an unquoted `$f` holding `--mtp-drafts 2` becomes one argument, and MTP silently does not load.

## Iteration 13 — Three-row verifier

One synthetic 10K stage profile split work into command buffers. The staged run and intact control agreed on all three scored IDs. The intact control took 138.68 ms GPU.

| Operation | GPU ms |
|---|---:|
| FFN including norm and transforms | 59.74 |
| Attention prep and GQA | 43.63 |
| GDN body including projections | 27.00 |
| Attention QKV / output | 4.16 / 2.24 |
| Output head and argmax | 4.17 |

Static three-row attention lets the compiler unroll the row loops. The selected path retains 32 splits, FP32 attention arithmetic, and the same causal boundaries. All nine forced token IDs matched on every tested attention arm.

| Attention layout | Synthetic verifier wall median |
|---|---:|
| Generic, 32 splits | 140.50 ms |
| Generic, 16 splits | 141.46 ms |
| **Static three rows, 32 splits** | **112.38 ms** |
| Static three rows, 16 splits | 113.72 ms |
| Static three rows, 8 splits | 115.08 ms |

- Projection sweep with static attention held fixed gave **136.70 ms** for the existing layout, 145.13 ms for paired output rows in two SIMD groups, and 182.17 / 182.49 ms for one row per SIMD group with four / two groups. All matched the control's nine IDs. Kept the existing projection layout.
- Real A/B/B/A decode was **13.74 / 16.29 / 15.87 / 13.76 tok/s**. Verifier wall time over 58 rounds was **11.57 / 9.52 / 9.78 / 11.55 s**.
- A second synthetic paired screen matched nine IDs across the integrated shared-source kernel, specialized prototype, and generic control. Median wall times were **126.78 / 139.36 / 173.44 ms** in that session.

## Iterations 10–12 — 10K benchmarks and wider verification

- Plain ReleaseFast decoded the real rename fixture at **8.00 tok/s**. Fixed depth-2 MTP without an explicit residency set reached **15.18 tok/s**, with 17.68 ms drafting and 179.30 ms verifying per round, 116/116 accepted drafts, and all 176 output IDs matching plain. System-wide swapouts grew 1,722.8 MiB. Standard-residency reruns stopped in prefill after large swapout increases.
- Earlier synthetic 10K MTP medians were **10.55 / 10.84 / 9.05 tok/s** for depths 1–3. Draft acceptance was 62.0% / 97.7% / 67.5%. Swap grew during those runs.
- A synthetic 10K depth-1 probe measured **5.98–6.00 ms** for one draft and **88.59 ms** for two-row verification. Its staged profile attributed 47.26 ms to FFN projections and 9.96 ms to attention prep and GQA.
- Prompt lookup replay against the saved rename trace committed 168 of 175 decode tokens at widths 8, 16, and 32 in 22, 12, and 7 passes, respectively. Width 32 averaged **24 tokens per verifier pass**. The short 262-token rollback prototype reached 17.09 / 20.09 tok/s at widths 8 / 16 with exact parity.
- CPU replay estimated **24.2 tok/s** at fixed width 32 and **29.7–30.0 tok/s** with adaptive widths up to 32–64. Estimates include modeled fallback cost and omit rollback and host overhead. The rename trace favors copying.
- The isolated adaptive MTP candidate increased depth on full acceptance and reduced it on rejection. Its parity and speed remain unverified. An earlier adaptive attempt exposed a GDN invariant. Full acceptance leaves final state in the current slot. A partial match selects its checkpoint.

| Width | Original verifier wall at synthetic 10K | Matrix attention wall | Matrix scored rows/s |
|---:|---:|---:|---:|
| 8 | 338.27 ms | 323.28 ms | 24.7 |
| 16 | 579.35 ms | 511.54 ms | 31.3 |
| 32 | 1,085.02 ms | 938.19 ms | 34.1 |
| 64 | 2,155.86 ms | 1,791.22 ms | 35.7 |

- The matrix probe scored all rows with the full output head. All 240 tested IDs matched sequential scoring on repeated synthetic input. Widths 8 / 16 / 32 previously reached 30.44 / 41.03 / 46.54 scored rows/s at depth 0. These measurements exclude drafting, rollback, and generation output.
- At width 32 the rename trace needs a verifier below **600 ms** at 24 committed tokens per pass, before extra costs. FFN projections alone took 456.79 ms GPU in a standalone width-32 screen. A wider split grid and 64 attention splits yielded no useful gain. A 128-wide projection K tile improved width 8 but lost at width 16. Prepacking FP16 Hadamard activations measured 904.17 vs 910.20 ms within control variation.
- The [mac-inference-optimisation skill](https://github.com/betizzel/mac-inference-optimisation) GPU probe measured **103.9 GB/s** median (87.2–107.3 GB/s over nine 512 MiB trials). Estimated one-token traffic at 10K is **7.73 GB** for packed weights, F32 tensors, KV, and GDN state. That implies a conditional resident bandwidth ceiling of **13.4 tok/s** for plain single-token steps. Actual DRAM traffic and usable residency remain unmeasured. Receipts are in `/tmp/local-infer-skill-run`.

## Iterations 0–9 — Baselines and retained changes

Historical synthetic medians use `tg128` for decode and `pp512` for prefill. Stock, plain Zig, and MTP each have separate columns.

| Workload | Stock llama.cpp | Zig + Metal plain | Zig + Metal MTP depth 1 |
|---|---:|---:|---:|
| Decode, depth 0 | 8.59 | 12.44 | 20.09 |
| Decode, depth 8,192 | 6.72 | 11.03 | 16.90 |
| Decode, depth 16,384 | 5.99 | 10.15 | 13.45 |
| Prefill, 512 tokens | 43.25 | 44.10 | Same batched prefill |

- **0–2** — Single-command-buffer Zig/Metal path on stock Q2 reached 9.89 tok/s at depth 0. Lossless PQ2-vt8 repacking of 401 matrices reached 11.61. Verified ternary codes, identical adjacent FP16 scales, exact repack round-trip, and exact greedy IDs on five prompts. PTQ1 saved weight bytes but lost in later extraction and lookup-table screens.
- **3–4** — Three-barrier vectorized FWHT and RMSNorm reached 11.84 tok/s. Concurrent dispatch and paired F32 alpha/beta reached 12.21. Fusing FFN gate/up/SwiGLU lowered occupancy and was reverted. GDN permutation/sign fusion stayed.
- **5–6** — Grouped split-KV GQA improved depth 8K / 16K to 11.15 / 10.49 tok/s in its own screen. FP16 GDN recurrent state halved state traffic while preserving the golden IDs. Matrix-based batched prefill reached 45.48 tok/s median on 512 tokens.
- **7** — The Q4_0 MTP head, split-KV verification, FP16 verify activations, and GDN checkpoints supported depths 1–3. All 26 historical greedy checks matched stock. Depth 2 reached **22.98 tok/s** at synthetic depth 0. Depth 3 reached **25.92 tok/s** on the short Fibonacci prompt. These are short-context results.
- **8** — FP16 single-token activations regressed to 12.32 tok/s and were reverted. A Metal indexing issue skipped SIMD groups in one 2D dispatch shape. Switching that probe to a 1D threadgroup with a manual SIMD index restored parity.
- **9** — Prefill tiles of 8/16/32/64 reduced padding while retaining four SIMD groups. At 8 / 16 / 32 prompt tokens, prefill rose from 6.84 / 13.27 / 25.35 to **28.54 / 40.01 / 44.99 tok/s**. Longer prompts stayed around 45–47 tok/s. All 11 paired cases matched. A one-SIMD-group variant was slower.

## External references

- PrismML measured **22.9 → 29.2 tok/s** for Bonsai 2.5 on an M4 Pro across 18 prompts with MTP kernels under test. [PrismML model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF#inference-speed)
- A drafter for the earlier Bonsai 2 reached **27–33 tok/s on code** and about **17 on chat** on an M4 Pro. [Bonsai 2 DFlash 2 measurements](https://huggingface.co/naklitechie/Qwen3.8-27B-DFlash2-ternary-bonsai2#measured-acceptance-live-mlx-ternary-bonsai-2-27b-m4-pro-24-gb)
- Prompt lookup led to larger gains on coding turns than chat for a different model on a 24 GB base M4. [OptiQ benchmarks](https://mlx-optiq.com/docs/speculative)

## Iteration 17 — pi-bonsai web tools + OrcaBonsai uncensored mode (2026-11-27)
- `tools/pi-bonsai-web.ts`: pi extension with `web_search` (DuckDuckGo HTML, Brave fallback; via curl because both rate-limit Node's fetch) and `web_fetch` (page → trimmed plain text, `max_chars`/`offset`). Loaded by `tools/pi-bonsai` with `-e`.
- OrcaBonsai2.5-27B-Uncensored (Continuum-AI-Corp, Apache-2.0) is a runtime refusal-direction ablation, not new weights: `y -= alpha (y·d) d` on all 129 residual writes (64 ffn_down, 48 ssm_out, 16 attn_output, embedding). Engine: `ablate_dir_f32` kernel + `maybeAblate` (defer in the leaf matmul helpers, after the 4 main-model embedding sites; MTP head untouched). Enabled by `LOCAL_INFER_ABLATE=<5120×f32 file>` (`LOCAL_INFER_ABLATE_ALPHA`, default 1.0). Off = code path unchanged.
- Direction: `models/orcabonsai-refusal-dir-f32.bin` (unit norm). Launch: `pi-bonsai --uncensored` (or `BONSAI_UNCENSORED=1 tools/bonsai-serve.sh`); separate state cache `~/.cache/bonsai-state-uncensored`; `/health` reports `mode`.
- Sanity: ablated run gives coherent output (28 tokens, MTP acceptance 57%). Refusal rate not measured here.
- Perf check (edit.short.txt, -c 2048 -n 128, --mtp-drafts 3 --hybrid 3): ablation off 35.3 / 36.2 / 35.5 tok/s, GEN_IDS md5 da8d92cb… (exact, unchanged); on 36.0 / 35.2 tok/s (no measurable cost). At alpha 1 the coding output is identical to stock; alpha 20 degrades to garbage, confirming the projection is live.
- Uncensored is now the default for pi-bonsai and bonsai-serve.sh; `pi-bonsai --standard` / `BONSAI_UNCENSORED=0` for stock.
- Live stats: server `GET /stats` (state prefill/decode/idle, live tok/s, TTFT, last request's prefill/cache/ctx); `tools/pi-bonsai-stats.ts` polls it every 250 ms while pi works and shows it in the footer.
- Cache-reusing compaction: `tools/pi-bonsai-compact.ts` (session_before_compact) calls server `POST /v1/bonsai/summarize`, which appends a summarize turn to the exact last prompt + raw generation, so the engine reuses the whole conversation state (only ~300 instruction tokens + the last reply are prefilled). Guards: session check (first/last summarized user messages must be in the server's last prompt), context-room check, overflow reason -> pi default. Any failure falls back to pi's default compaction. Estimated ~2-3 min per compaction vs ~7. Not yet run end to end.

## Iteration 18 — making pi-bonsai usable; real-world prefill/decode

**pi side**
- `tools/pi-bonsai-caps.ts` (new, loaded by `tools/pi-bonsai`): `read` is capped at 150 lines per call (`BONSAI_READ_LINES`). Any tool text over 3,000 chars (`BONSAI_TOOL_CHARS`) keeps the first 60% and last 40%, with a note on how to narrow. The system prompt mentions the caps.
- `~/.pi/agent-bonsai/settings.json`: `keepRecentTokens` 4000 → 2500.

**Measured through `--serve` (scratchpad `drive.py`, fresh prompts, ELK stopped)**
- Prefill is 46.7–48.5 tok/s at ~2K (was ~33 in the server log while ELK was running). Memory pressure was the main loss.
- Per-chunk timing (`LOCAL_INFER_CHUNK_LOG=1`) on a 7.4K prompt: a 64-token chunk takes 1262 ms at pos 0, climbing to ~1880 ms from pos ~5K. Depth explains ~200 ms of that (pprof: 1470 ms at d=8192 cold); the rest is thermal throttling after ~2 min of load on the fanless Air. The average was 38.7 tok/s. A back-to-back run started hot measured 33 tok/s prefill.
- Decode on "explain this code" text: MTP depth-3 acceptance is a1=0.74, a2|a1=0.61, a3|a2=0.68 (2.5 tokens per 4-row pass). About half of lookup rounds match 0.

**Engine changes (all bit-exact: same GEN_IDS md5 `da8d92cb…`, and the serve A/B outputs matched)**
- **Adaptive verify width** (default on, `LOCAL_INFER_ADAPT=0` turns it off): the MTP head now also outputs the softmax probability of each draft (`top1_prob_stage1/2` kernels, `draft_prob` buffer). Each round verifies the draft prefix k that maximizes (1+Σ∏p)/(draft + V_{k+1}), with V = 73/82/93/116 ms (`LOCAL_INFER_VCOST`). The probabilities are well calibrated (p ≥ 0.9 → ~97% accepted). Decode went 17.8 → 20.0 tok/s on a cool 1.8K run; by GPU cost per round it's ~10–12% cheaper.
- **`mm_pq2_n128_k32`** (bench/mm `v_n128_k32`) is used for prefill matmuls with m%64==0 and n%128==0 (`LOCAL_INFER_MM128=0` turns it off). Prefill went 48.47 → 50.17 tok/s on edit.short with identical IDs.
- Logging: `[accept]` per-request acceptance histograms and `[calib]` probability bins in the serve stderr.

**Ceiling.** At 64 rows the GPU does ~2.7 TFLOPS, about 50 tok/s cold. Sustained throttling brings it down to ~34–38 at 5K+. 60 sustained would need more than the f16 MMA peak (3.45 TFLOPS); SME shares the same power and heat budget. Active cooling under the chassis is the cheapest real gain.
Backups: `.backup/pre-vbench/*.pre-adapt`.

## Iteration 19 — ANE go/no-go (Core ML, coremltools 9.0, CPU_AND_NE)
- ANE fast path needs a per-tensor LUT. Exact Q2_0 (per-128 scales) expressed as 40 K-slices runs on the ANE but at 9.3 ms/FFN block (T=64), vs GPU ~13 ms: 1.4x.
- Fast format (per-tensor LUT + per-row scale = flatten each row's scales to its mean): 2.54 ms/FFN block at T=64 (13.5 TFLOPS), 1.81 ms at T=1/4.
- The ANE keeps a private wired copy of its weights (+663 MB per 511 MB package): no sharing with the GPU, so work must be split by rows/layers, not duplicated.
- ANE decode bandwidth ~37 GB/s effective, against ~100 on the GPU: moving FFN fully to the ANE slows decode (~116 vs ~64 ms per 4-row pass).
- Quality of the flattened scales (teacher-forced, 2048 tok, edit.txt): orig top1 23.30%, FFN-flat 22.33%, all-flat 23.60%. Argmax agreement with the original: FFN-flat 64.1%, all-flat 42.6%. The flattened model is a different model; top-1 looks similar but this fixture is a weak test.
- Verdict: no-go for now. Exact format gives at most ~+15–20% prefill from a split; fast format ~+35% but flips 36% of argmaxes (needs real evals plus a fine-tune or calibration of the per-row scales). Decode is not helped. On a fanless Air the ANE also adds heat to an already throttled chassis.
- Artifacts: scratchpad/ane/*.py, models/rowscale-{ffn,all}.zbonsai (APFS clones, delete when done).

## Iteration 20 — prompt cache that actually hits for pi
- In-session reuse was already near-optimal: each pi request prefilled only the new tool output (e.g. 3181 tokens, reused 1978 = the whole previous state).
- The miss was the first request of every session (~1.4K tokens cold, 26–30 s). The disk snapshot is keyed on the exact system message, and pi's system message changed per project (trailing `<cwd>`) and per day (date in the web_search description). Four snapshots in the cache, none reusable.
- Fix (tools/bonsai_server.py `_stabilize`): strip the trailing `<cwd>` block and "Today is YYYY-MM-DD." from the system message and tool descriptions, and prepend them (date pinned per conversation) to the first user message.
- Verified: a fresh server, a new project dir, first request reused 1110/1153 tokens from disk, 3.1 s vs 27.1 s cold.
- Any edit to pi-bonsai-system.md or the tool set costs one cold first request, then it is cached again.

## Iteration 21 — porting the engine to Ternary Bonsai 2 9B (Zig + Metal, same engine)
- Model: `prism-ml/Ternary-Bonsai-2-9B-gguf`, Q2_0 (2.56 GB; same ternary weights as PQ2_0/PTQ1_0, our repack format). Base Qwen3.5-9B: 32 layers (24 GDN + 8 attention), hidden 4096, FFN 12288, GDN 32 v-heads / 16 k-heads (d_inner 4096), attention 16 q-heads / 4 KV heads × 256, separate LM head, Hadamard block 4096, sign widths 4096/12288.
- Kernels: every 27B literal is now a macro from a compile-time prelude built from the GGUF (N_EMBD, N_FF, D_INNER, Q_DIM, N_HEAD, N_HEAD_KV, KV_DIM, GQA, KV_ROWS, N_VH, N_KH, VH_PER_KH, GDN_KOFF, GDN_VOFF, HAD_BLK). Each macro equals the old literal for the 27B. The split-KV and flash-prefill kernels used their 6 simdgroups both as the 6 q-heads per KV head and as 3 K + 3 V loaders; that is now GQA and GQA/2.
- Hadamard 4096: new fused `fwht_4096_tg1024_f4` (same Sylvester butterfly network, two more cross-simdgroup stages, 16 KB TG memory). The 27B keeps the 1024 path, selected at compile time.
- Signs: loaded by matching segment width instead of position (the 9B's 4096 segment serves n_embd, d_inner and the attention output).
- MTP: the sidecar loader computes tensor offsets from the shape (reproduces the 27B's fixed offsets exactly). The 9B sidecar is built from `blk.32` of the PQ2_0-MTP-Q8_0 GGUF, fetched by byte range and converted Q8_0 → Q4_0 (llama.cpp reference rounding).
- CLI: a non-default `-m` gets its own `<model>.PQ2_vt8.zbonsai` cache and never the 27B MTP sidecar by default.
- Both shape sets compile through the Metal API (67 kernels each).

## Iteration 22 — Bonsai 2 9B: correct, fast, wired into pi
- Repack: all 401 matrices verified bit-exact in 4.2 s (2.1 GB `.PQ2_vt8.zbonsai`). MTP sidecar: 137 MB.
- Bug found by bisecting with new env debug knobs (`LOCAL_INFER_DUMP_H=1` prints the hidden state after the active layers on the per-token path; `LOCAL_INFER_FORCE_STEP=1` runs the prompt through the per-token path; `--dump-logits` now works on both paths). Per-token decode matched llama-eval-callback `l_out-0..31` exactly. Batched prefill diverged at layer 3, the first attention layer: `attn_prep_norm_rope_kv_batch` still had the 27B q row stride `m * 12288`. It is now `2 * Q_DIM`.
- Correctness: greedy output matches llama.cpp character for character (562/562 chars, 128 tokens), plain and with MTP drafts 1/2/3. The 27B is still bit-exact (GEN_IDS md5 da8d92cb…).
- Speed (M4 Air, fanless):

  | | llama.cpp | ours plain | ours MTP d3 + hybrid 3 |
  |---|---:|---:|---:|
  | Decode, short chat | 31.9 (tg64) | 41.5 | 72.8 (acc 78%) |
  | Decode, edit task (copy-heavy) | — | — | 109.5 (acc 100%) |
  | Decode at 10K context | — | — | 89.5 |
  | Prefill, 512–570 tokens | 187.4 (pp512) | 157–163 | same |
  | Prefill, 10K tokens | — | 146.8 | same |

  MTP depth sweep (chat prompt): d1 66.1, d2 69.3, d3 72.8 tok/s. d3 stays the server default.
- Prefill pprof (64-token chunk): FFN 252 ms, GDN projections 80 ms, attention projections 23 ms, everything else ~20 ms, out of 378 ms. That is ~2.5 TFLOPS in the PQ2 MMA kernel, so it is compute-bound. Tried a BK=64 variant of `mm_pq2_v` (half the barriers): 5% slower, reverted. Closing the remaining ~15% to llama.cpp needs a GEMM rewrite.
- Server/pi: the 9B template (stock Qwen3.5) has no `reasoning_effort`, and at "low" it reasoned for 600+ tokens on a one-liner. Low effort now turns thinking off when the template has no effort control; medium/high still think. `bonsai-9b` added to `~/.pi/agent/models.json` (backup `.backup/pi-models.json.pre-9b`); `pi-bonsai --9b` selects it.
- pi end to end (`pi-bonsai --9b -p ...`): tool call plus answer correct. Cold 1426-token system prompt prefill 8.9 s, cached follow-up TTFT 0.33 s, generation 70–87 tok/s.
- Backups: `.backup/kernels_mvp.metal.pre-12288fix`, `.backup/model.zig.pre-dumph`, `.backup/bonsai_server.py.pre-9beffort`, `.backup/pi-bonsai.pre-9bmodel`.

## Iteration 23 — prefill hill-climb vs llama.cpp (9B)
- Ceiling (bench/mma): f16 simdgroup MMA peaks at 3.5–3.6 TFLOPS on this M4. llama.cpp pp512 = 187 tok/s ≈ 2.6 TFLOPS effective.
- New harness `bench/mm9` (9B shapes, M rows via MROWS, VARS list, reference = production kernel). Findings:
  - **Grid starvation was the main loss.** At 64-row chunks the N=4096 matmuls (down, out) launch only 32 threadgroups and run at 2.05 TFLOPS; at 256 rows every shape reaches ~2.75–2.8.
  - BM=128 tiles spill registers (0.3 TFLOPS). Double-buffered TG tiles: slower. Per-simdgroup private decode with no TG barriers: no gain. Transposed product (weights untransposed): slower.
  - **f16 activations, read directly from device memory by each simdgroup, BK=64** (`mm_pq2_h64`): +6% in isolation, bit-exact.
- Shipped:
  - Prefill chunks 256 rows (`prefill_bm`, `LOCAL_INFER_PCHUNK`). Every p_ buffer and the 1 MB gate offset fit 256 rows (comptime check).
  - Flash prefill rb2 is the default (`attn_mode` 4): +2–4%.
  - `hadamard_fwd_batch_dual` writes an f16 copy into `p_x16`; `mm_pq2_h64` reads it only when its input buffer is that Hadamard output (`x16_src` provenance, cleared when a matmul writes the buffer). `LOCAL_INFER_MMH16=0` disables it.
- Results (warm `--bench`, 9B, plain):

  | | llama.cpp | before | now |
  |---|---:|---:|---:|
  | pp512 @ d0 | 187.4 | 166 | **189** |
  | pp512 @ d4096 | 170.6 | 161 | **174** |
  | pp512 @ d8192 | 157.1 | 145 | **158** |
  | tg @ d4096 / d8192 (plain) | 30.5 / 27.5 | — | 39.3 / 37.4 |

  Correctness: 9B greedy still matches llama.cpp; 27B GEN_IDS md5 still da8d92cb….
- Where prefill time goes now: GEMMs at ~2.9–3.0 TFLOPS (~85% of MMA peak), plus flash attention at depth (~1 ms/token at 8K). The attention kernel keeps Q (32 fragments) and O (32 fragments) in registers per simdgroup, which caps each K/V fragment at 1 MMA per load; a rewrite with Q in TG memory and multi-head tiles is the next attention step.
- A large prefill margin over llama.cpp is not available from the GPU alone: it is within ~15% of peak. The remaining big lever is co-processing on the ANE (Iteration 19: exact-format FFN ran 1.4× faster there than on the GPU).

## Iteration 24 — flash-attention prefill rewrite (9B): gaps to llama.cpp closed at every depth
- Harness `bench/fa9` (fa9.m + variants.metal + pv.metal): times prefill attention kernels on the 9B shapes at any depth against the old kernel, with maxdiff.
- Findings: per-tile overhead and latency dominated, not loads. QK S-fragment chains are latency-bound; split accumulators spill (Qf[32] + O[32] fill the register file); TG memory caps K+V at 32-key tiles; transposed device loads are slow but untransposed V from device is fine.
- Step 1 (attn_mode 6, `fa_pipe`): QK of tile t+1 interleaved with PV of tile t, plus a lazy O rescale (skipped when no row max moved, bit-exact). 16K: 71 → 57 ms.
- Step 2 (attn_mode 7, default, `fa_pv` → `attn_gqa_flash_prefill_pv64_rb2`): 64-key tiles, only K staged in TG memory (32 KB), V read from device, lazy rescale. 16K: 57 → 38 ms (1.83 TFLOPS); 4K: 15.1 → 10.2 ms. Pipelining on top of 64-key tiles was slower (rb2 39.2, rb4 45.4, rb1 51.5 ms at 16K).
- The 64-key tiles read V rows past kmax (masked with P=0), so the KV caches (main and MTP) are now padded to a multiple of 64 rows and zero-filled at init (new `metal_blit_fill` in the shim) so those rows are always finite.
- Correctness: 9B greedy output matches llama.cpp (p512, up to the EOS rendering); `--attn-compare` rel 1–2e-4 (same as before). 27B GEN_IDS md5 da8d92cb… unchanged.
- 9B pp512 at depth, cooled (llama.cpp numbers from Iteration 23, same method):

  | Depth | llama.cpp | ours before | ours now |
  |---|---:|---:|---:|
  | 0 | 188 | 192 | 192 |
  | 4096 | 171 | ~178 | 187 |
  | 8192 | 157 | ~165 | 178 |
  | 16384 | 150 | 146 | 160 |

  Decode at depth (plain, tg32): 39.1 at 4K, 37.3 at 8K, 33.8 at 16K.
- ANE recheck on the 9B: the per-128 block scales are not low-rank (relative L2 residual ~6% even at rank 16), so a fast-format (per-tensor LUT) FFN cannot be made exact by batching R rank-1 passes. The exact sliced format stays at ~1.4× the GPU FFN speed (Iteration 19). Upper bound for a token-split FFN with per-layer sync: FFN is ~67% of prefill → ~1.6× prefill in theory, realistically ~1.2–1.3× on the fanless chassis, plus ~2 GB extra wired for the ANE weight copy, a Core ML bridge, and coremltools must be reinstalled (no longer present).

## Iteration 25 — ANE FFN co-processor for 9B prefill (orthogonal leap): pp512 267 tok/s, 1.42× llama.cpp
- coremltools 9.0 in `.venv-ane` (Python 3.13). Scripts: `bench/ane9/` (ffn9.py builder/reference, export9.py, diag*.py, loop.py, both.sh).
- Exact Q2_0 FFN on the ANE: per-tensor LUT {-1,0,1} codes, one conv per 128-column slice times the per-(row,slice) scale (gate+up fused: 32 slices, down: 96), the 4096-block Hadamard as a grouped conv with ±1/64 weights (signs folded in). Every op lands on the ANE (compute plan checked).
- Gotcha: `mb.silu` (and `mb.sigmoid`) on the ANE is a coarse approximation (3.8% error, the whole FFN error). `x / (1 + exp(-x))` is accurate (4e-4). FFN rel L2 vs fp32 reference: 6.2e-3.
- Speed per layer, 9B FFN: ANE 13.9 ms at T=128, 31 ms at T=256; GPU ~13–14 ms for 128 rows. In-graph transposes + fp32 cast cost 3.2 ms, so layout is done on the GPU (`ane_pack_x` / `ane_unpack_y`) and the ANE graph is channel-major f16 in/out.
- Contention (both busy): GPU prefill −4–7%, ANE −3%. Decode drops 41 → 30 under contention, so the ANE runs only during prefill. Decode is bandwidth-bound (~108 of ~120 GB/s) and the ANE shares the bus, so it cannot speed up decode.
- Engine: `src/ane_shim.m` (Core ML bridge, caller-owned f16 buffers via outputBackings), `metal_cmd_commit` / `metal_cmd_wait_release`. On a full 256-row prefill chunk, per layer: commit up to the FFN input + pack → GPU FFN rows 0..127 committed → ANE FFN rows 128..255 at the same time → unpack into p_proj. Falls back to the GPU on any ANE failure. Enabled by `LOCAL_INFER_ANE=<dir>`; models: `models/bonsai2-9b/ane/ffn_L{0..31}_T128.mlmodelc` (1.4 GB disk). First load compiles for ~73 s, then ~1.2–1.4 s.
- Correctness: 9B greedy output on p512 still matches llama.cpp (up to the EOS rendering). The ANE path is 9B-only; the 27B never loads it.
- 9B pp512, cooled: d0 194 → 267, d4096 187 → 246, d16384 160 → 196 (llama.cpp 188 / 171 / 150). tg unchanged. Extra wired ~2.1 GB.
- Server: `BONSAI_MODEL=9b` now defaults to ctx 65536 with the ANE on (`BONSAI_ANE=0` to turn it off); pi's bonsai-9b contextWindow is 57344 (compacts at ~53K). Real server request: 3501-token prompt prefilled at 226 tok/s, gen 46 tok/s, peak wired 5.3 GB.

## Iteration 26 — what Core ML actually builds for the ANE, and the exact-format ceiling
- Compile pipeline: `.mlmodelc` (MIL) → espressoc (MIL 3406.3.1, ANECompiler 3405.2.1) → an e5 bundle per model in `~/Library/Caches/local-infer/com.apple.e5rt.e5bundlecache/24H32/…/H16G.bundle` (H16G = this ANE). The ANE binary itself is kept by `aned` (the bundle only holds `model.anehash`). Each 9B FFN layer is ONE `main__Op0_AneInference` op: no CPU segments, no hidden round trips.
- Exact weight formats for gate+up (24576×4096) at T=128 (`bench/ane9/fmt9.py`):

  | Format | Runs on | ms | TFLOPS | rel err | weights |
  |---|---|---:|---:|---:|---:|
  | slice (production: 32 convs, per-tensor LUT + per-slice scale) | ANE | 11.9 | 2.16 | 1.3e-3 | 27 MB |
  | LUT per (row, 1/2/8 blocks), 2/3/6-bit | CPU (not ANE) | 11.1–11.3 | 2.3 | 7.7e-3 | 31–88 MB |
  | LUT per row, 8-bit (exact: 0 and ±s of all 32 blocks) | ANE | 9.45 | 2.73 | 7.5e-4 | 113 MB |
  | dense fp16 | ANE | 8.55 | 3.01 | 7.5e-4 | 201 MB |
  | per-row scale + per-tensor LUT (LOSSY, the fast path) | ANE | 3.45 | 7.47 | 6.6e-2 | 25 MB |

- The ANE's fast path (~7.5 TFLOPS here) exists only for a per-tensor LUT with per-output-channel scales. Per-block LUTs fall back to the CPU; a per-row 8-bit LUT stays on the ANE but is barely faster than slicing at 4× the memory (~5.4 GB for all layers). Any exact format tops out near the dense ceiling (~3 TFLOPS), so production slicing is within ~25% of the best exact ANE format and uses the least memory. Kept as is.
- The real ANE unlock (≈3.4× on the FFN) needs per-row scales, i.e. a requantized model: lossy (Iteration 19: naive row-mean flips 36% of argmaxes), so it needs calibration or a short fine-tune plus a real quality eval.
- Side finding: Core ML on the CPU (BNNS/SME) ran the gate+up at ~2.3 TFLOPS. A three-way GPU+ANE+CPU split could add ~20% FFN throughput, but only with larger prefill chunks (≥384 rows; the GPU path needs multiples of 64), and it pegs every unit on a fanless chassis.

## Iteration 27 — agent harness for the 9B (no training): tools shaped for a small model

Grounded in SWE-agent's agent-computer-interface results (summarized search, windowed reads, lint-on-edit, explicit empty output) and Aider's edit-format findings. Every tool result costs prefill time, and every failed call costs a whole turn, so each change either shrinks what the model reads or removes a wasted turn.

- `tools/pi-bonsai-search.ts` (replaces pi's grep): ripgrep that respects .gitignore. Up to 60 hits: line-numbered matches grouped under each file, with optional context. More than 60: per-file counts plus "narrow with path/glob". No hits: retries case-insensitively. An invalid regex is retried as a literal. pi's built-in find and ls are now enabled too.
- `tools/pi-bonsai-aci.ts`:
  - After edit/write, a syntax check runs (py, js, sh, zig, go, rb, toml, json). An edit that breaks a file that parsed before is reverted and returned as an error with the parser message.
  - A failed edit gets the closest matching lines, with line numbers, so the retry can copy them.
  - An empty bash result says "(command succeeded with no output)".
- `tools/pi-bonsai-web.ts`:
  - web_search queries DuckDuckGo and Brave in parallel, then merges by rank (agreement first), dedupes URLs and allows at most 2 results per site. DuckDuckGo lite is the fallback.
  - web_fetch takes `query`, which returns only the paragraphs that match it (in page order, within max_chars) instead of the head of the page.
  - GitHub blob URLs are fetched as raw.
- `tools/bonsai_server.py`: tool-name and parameter aliases (read_file→read, shell/cmd→bash, search→grep, str_replace→edit, file_path→path, old_str→oldText, …), applied only against the tools the client offered.
- Caps are per model, set by pi-bonsai:
  - 9B: 250 lines per read, 8000 chars per result (it prefills ~250 tok/s).
  - 27B: 150 lines, 3000 chars.
  - The system prompt is templated with these numbers and teaches a locate → read window → edit → verify loop.
- Backups are in tools/.backup (*.pre-v2, *.pre-alias, pi-bonsai.pre-tools-v2).
- Smoke tests on the 9B (pi-bonsai -p):
  - A planted off-by-one bug in a Python median: fixed and verified in 6 tool calls, 33 s.
  - A read-only repo question: grep → 3 targeted reads → correct file:line answer, 22 s end to end. Prefill was 1.7–4.1 s per turn and decode 51–85 tok/s with MTP.
- Fixed bonsai-serve.sh: the 27B's `BONSAI_CTX=16384` default was set before the 9B branch, so the 9B always started at 16K while pi assumed ~57K. The 9B now really starts at 64K.
- Note: `pi -p` from a non-interactive shell needs `< /dev/null`, or it waits on stdin.
- web_search now uses agent search services first, both free and keyless (rate-limited per IP; checked 2026-11-27):
  - Order: Exa `mcp.exa.ai/mcp` → Parallel `search.parallel.ai/mcp` → the DuckDuckGo/Brave scraper. `BONSAI_SEARCH=scrape` keeps queries off the services.
  - Each result carries its best query-matching passage, about 2.5K chars in total (`BONSAI_SEARCH_CHARS`).
  - Measured 0.6–1.3 s per search, versus 1.2–1.9 s for the scraper, and the top results were far more on-target.
  - web_fetch falls back to Exa's, then Parallel's, page fetch when a direct fetch fails or returns under 400 chars of text (JS pages, bot walls; npmjs.com now reads in 0.6 s).
  - Live 9B test: a Zig 0.15 stdout question took 1 search, 0 fetches and 23 s, and the answer was correct with 3 citations.
- Thinking is now on by default for the 9B: pi-bonsai passes `--thinking medium`. Override with `BONSAI_THINKING=off|low|high` or your own `--thinking`.
  - The server maps effort none/low to no thinking on the 9B (its template has no effort levels), and medium/high to thinking on. Checked offline with build_prompt.
  - The 27B keeps pi's settings default.
- Long-task test (bench/agent/game1, TASK.md: an original one-button cave-flyer canvas game; web search allowed): the 9B wrote index.html (87 lines) and game.js (346 lines) in 145 s with 9 tool calls. It did not search the web. `node --check` passes and the start screen renders, but the game is **not playable**:
  - The canvas size is never set, so it stays at the browser default of 300×150, stretched.
  - `player.y` is never updated from the velocity, and gravity is 0.8 px/s² (per-frame constants used with a delta in seconds).
  - The player moves right instead of the world scrolling. `nextColumnX` is never decremented, so no column ever spawns.
  - The score increments every frame once x is capped, and touching the floor grounds the creature instead of ending the run.
  - Decode fell to ~25–35 tok/s while writing long fresh code (low MTP acceptance); prefill stayed at 0.3–3.4 s per turn.
  - Takeaway: the 9B produces plausible code in one shot but never runs it, and nothing in the harness lets it test a canvas game. A long task needs a feedback loop (a headless play-test or tests it can run), or the 27B.
- Fix round 1 (game1): the same pi session was continued with a player-style bug report (symptoms only), and the 9B rewrote game.js. Not yet play-tested.
- New `tools/pi-bonsai-browser.ts` (`browser` tool, wired into pi-bonsai). It runs the installed Chrome headless over CDP, with no downloads.
  - Kept from agent-browser and Playwright MCP: a persistent session, batched actions, and `snapshot` with @e refs for interactive elements only.
  - Added for canvas games: an ASCII canvas picture with a color legend, `eval` for JS state, key/hold, and console errors after every call.
  - Tested offline (fill, click, text, a moving canvas picture, an uncaught error). The 9B has not used it yet.

## Iteration 28 — `lut6_km` ANE FFN + GDN/Attn projection offload: pp512 458 tok/s (2.44× llama.cpp) (2026-12-02)
- **Decode quick wins (`r8` verify + 9B MTP cost table):**
  - Ported the 8-rows-per-simdgroup layout (`mul_mv_t2r8_pq2_vt8_f16`, `mul_mv_t3r8_pq2_vt8_f16` in `src/kernels_mvp.metal`, wired in `src/model.zig`). Bit-identical `GEN_IDS` across `--mtp-drafts 1/2/3` in 4-layer slice and full 9B A/B (`60.23 → 61.12` tok/s on our chat prompt, 3-row verify `-6%`).
  - Added 9B-specific MTP `vcost` (`0, 26, 26, 28.5, 35.5`) and `draft_cost = 12` in `src/main.zig` (`n_layers <= 32`), preserving `LOCAL_INFER_VCOST`.
- **Ruled-out levers (standalone microbenchmarks):**
  - **`PQ1_58` (5 trits/byte decode, `bench/pq158/`):** packed 128-K block into 208 B + 16 B scales (224 B vs 272 B = 17.6% less DRAM traffic). On M4 at `M=1` (`12288×4096` rotated across 384 MB): baseline `mv_pq2_vt8` `140 µs` (95.4 GB/s) vs arithmetic unpack `276 µs` (1.95× slower) and TG LUT unpack `191 µs` (1.36× slower). Unpack cost exceeds DRAM savings; dropped.
  - **Factored 64×64 Hadamard on ANE (`bench/ane9/test_had64.py`):** dense `13.53 → 12.83 ms` (`-0.70 ms/layer`, `rel_l2 4.12e-3`), too small to export alone.
  - **Exact `constexpr_blockwise_shift_scale` (`w4_blk128`/`w8_blk128` in `bench/ane9/test_fast_fmt.py`):** fell back to CPU (`~11.4 ms`, no gain).
  - **4-bit k-means LUT (`lut4_km` in `bench/ane9/test_lut4_opt.py`):** `4.93 ms`, 78 MB/layer, `rel_l2 2.13e-2` (dropped for accuracy).
- **Breakthrough — `lut6_km` (k-means 6-bit per-tensor LUT + FP16 per-row max scale):**
  - Because `max/min` block scale ratio within a row is median `1.32`, 31 symmetric positive k-means centroids (`uint6` `constexpr_lut_to_dense`, 63 levels) + per-row `rmax` hits the M4 ANE fast path with **100% ANE placement** (`MLComputePlan` checked):
    - Layer 0 full FFN (`T=128`): `4.52 ms` (**8.55 TFLOPS**, 3.0× faster than `13.62 ms` exact `slice`), `rel_l2 7.46e-3` (vs `6.15e-3` exact).
    - Layer 0 GDN `qkv+gate` (`12288×4096`, `T=128`): `3.02 ms` (4.27 TFLOPS, `rel_l2 3.63e-3`, 36 MB).
    - Layer 3 Attn `q+k+v` (`10240×4096`, `T=128`): `2.11 ms` (5.08 TFLOPS, `rel_l2 5.48e-3`, 30 MB).
- **Engine integration (`src/model.zig`, `src/kernels_mvp.metal`, `bench/ane9/export9_fast.py`, `export9_proj_fast.py`):**
  - Multi-slice `T=128` ANE FFN + `prefill_bm = 512` (`LOCAL_INFER_PCHUNK=512`, `LOCAL_INFER_ANE_ROWS=384`, dynamic `gate_byte_off`), plus tail-chunk ANE guard fix.
  - ANE offload for GDN (`qkv+gate`) and Attention (`q+k+v`) input projections (`dispatchBatchGdnProjAne`, `dispatchBatchAttnProjAne`, `ane_unpack_split2`, `ane_unpack_split3`; `LOCAL_INFER_NO_ANE_PROJ=1` disables).
  - Wired into `tools/bonsai-serve.sh` as `BONSAI_ANE=fast`.
- **Full 9B results (`models/bonsai2-9b/ane-lut6`, 512 chunk, 128 GPU / 384 ANE, `run_safe.sh`, 0 MB swap):**
  - `pp512 @ 0K`: `428.8 / 455.5 / 458.4 tok/s` (vs `259.5 / 263.3 / 266.0` exact ANE here; **2.44× llama.cpp**). Warm ANE load: `~420–556 ms`.
  - `pp512 @ 4K`: `350.2 / 382.6 tok/s` (vs `224.8 / 232.4` exact ANE; **2.24× llama.cpp**).
  - `pp512 @ 16K`: `282.3 / 285.6 tok/s` (**1.90× llama.cpp**).
  - Peak extra wired: `8,142–8,673 MB` (vs `4,926–5,172 MB` exact ANE), `0 MB` swap delta.
  - Quality (809-token Qwen chat prompt, 64 greedy tokens): `lut6_km` FFN-only (`0/256`) matched **64/64** tokens identically; `lut6_km` FFN+Proj (`128/384`) matched **62/64** tokens identically (only `"Ternary Matrices"` → `"Ternary Weights"` at tokens 35–36).
