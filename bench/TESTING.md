# Testing rules (16 GB machine)

A full model process needs ~9 GB (6.8 GB weights + KV + buffers + MTP). Two at once, or one with
other heavy apps open, swaps the machine into a hang. So:

1. **Everything that touches the GPU goes through `bench/run_safe.sh`.**
   It takes a global lock (one GPU job at a time), refuses to start without enough free memory,
   and kills the job if system swap grows >256 MB, memory pressure goes critical, or it times out.
   Full-model runs are refused unless `ALLOW_FULL_MODEL=1` (owner only, nothing else running).

2. **Default to slice mode.** `--layers 4` (env `LOCAL_INFER_LAYERS=4`) loads and runs only the first
   4 layers (3 Gated DeltaNet + 1 full attention) on real weights: ~1 GB peak, loads in ~1 s.
   Token IDs are meaningless as text but deterministic, so they prove two code paths are identical
   (old vs new kernel, cold vs restored state, plain vs speculative decode).

3. **Kernels are tuned in `bench/lut/bench`** (standalone microbench, ~1 GB), not in the model.

4. **Long context without the 5-minute prefill:** use synthetic depth (`--bench --bd 10000`) or the
   prompt-state cache.

5. **Full 10K runs only at milestones**, one at a time, with other heavy apps closed.

Examples:

```sh
bench/run_safe.sh --need-gb 2 --timeout 180 --layers 4 -- \
  ./zig-out/bin/local-infer --bench --bd 4096 --bp 64 --bn 16 --reps 3 -c 8192 --no-residency-set

ALLOW_FULL_MODEL=1 bench/run_safe.sh --need-gb 10 --timeout 900 -- \
  ./zig-out/bin/local-infer -f /tmp/local-infer-10k/edit.txt -c 10272 -n 176 --mtp-drafts 2 --no-residency-set --ids
```
