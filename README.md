# local-infer

A from-scratch inference engine for **ternary-weight LLMs on Apple Silicon**, written in Zig with hand-written Metal kernels, plus an agent harness that turns the model into a local coding agent.

Target hardware: the cheapest serious Mac there is: a **16 GB, fanless M4 MacBook Air**. No cloud, no API key.

Models:
- **Ternary Bonsai 2 9B** (`prism-ml/Ternary-Bonsai-2-9B-gguf`, Q2_0, 2.56 GB): the default.
- **Ternary Bonsai 2.5 27B** (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, Q2_0, 7.67 GB): same engine, slower.

## Results (Bonsai 2 9B, 16 GB M4 MacBook Air)

| Metric | llama.cpp | local-infer |
|---|---:|---:|
| Prefill pp512, empty context | 188 tok/s | **267 tok/s** (GPU + Neural Engine; 194 GPU only) |
| Prefill pp512 at 4K context | 171 | **246** |
| Prefill pp512 at 16K context | 150 | **196** |
| Decode, short chat | 31.9 | 41.5 plain, **72.8** with MTP speculative decoding |
| Decode, code-edit task (copy-heavy) | — | **109.5** |
| Decode at 10K context | — | **89.5** |
| Context window | — | **64K** |

- Greedy output matches llama.cpp character for character, with and without speculative decoding.
- GPU prefill runs at ~80% of the measured f16 matrix-unit peak (~3.55 TFLOPS); decode at ~85–90% of memory bandwidth.
- llama.cpp numbers are the stock build (b12359) with full GPU offload and flash attention, measured on the same machine with the same method.

As a coding agent (the `pi` agent on top of the engine, 9B, thinking on):

| Task | Result | Wall time |
|---|---|---:|
| Fix a planted bug and run the test | fixed, 9 tool calls | 45 s |
| Repo question needing a `file:line` answer | grep + 3 reads, correct | 22 s |
| Web question (Zig 0.15 stdout API) | 1 search, correct, 3 citations | 23 s |

## What is in here

| Path | What |
|---|---|
| `src/` | The engine: GGUF loader, lossless repack, Metal kernels, model, tokenizer, prompt-state cache, Neural Engine bridge |
| `tools/` | OpenAI-compatible server and the agent harness (`pi-bonsai` + extensions) |
| `bench/` | Microbenchmarks for every kernel family, the ANE experiments, the memory-safety runner, agent tasks |
| `docs/ENGINE.md` | How the engine got faster than llama.cpp, step by step |
| `docs/HARNESS.md` | The agent tools, and why each one is shaped the way it is for a small model |
| `progress.md` | The full lab notebook: every iteration, measurement, dead end and reverted idea |

## Highlights

- **Ternary weights, decoded in-kernel.** The Q2_0 GGUF is repacked once, losslessly and bit-verified, into a layout built for the Metal kernels (`PQ2_vt8`). Matmuls decode the ternary codes in registers.
- **Hybrid architecture.** Bonsai is Qwen3.5-based: Gated DeltaNet linear-attention layers plus a few full-attention layers, with a Hadamard rotation in front of the ternary matrices. All of it runs as fused Metal kernels.
- **Speculative decoding with the model's own MTP head**, plus prompt lookup, with an adaptive verify width chosen from the draft's calibrated probabilities. Output is bit-identical to plain decoding.
- **The Apple Neural Engine as a co-processor.** During prefill, half of every FFN block runs on the ANE through Core ML while the GPU does the other half. The ANE weights are the exact ternary weights, not a lossy requantization. This is the +38% prefill step.
- **Flash-attention prefill rewrite** that closed the long-context gap to llama.cpp.
- **Built to not crash the machine.** Every GPU run goes through `bench/run_safe.sh`, which holds a global lock, checks free memory and kills the job if swap grows or memory pressure goes critical.

## Requirements

- Apple Silicon Mac (developed on M4, macOS 15), 16 GB RAM.
- Zig 0.17.1.
- Python 3 (server). Optional: Python 3.13 with `coremltools` 9.0 for the Neural Engine models.
- Optional, for the agent: [`pi`](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) 1.6+, Node 25+, ripgrep, Google Chrome (for the `browser` tool).

## Setup

```sh
zig build -Doptimize=ReleaseFast
```

Models go in `models/` (not in the repo):

```sh
mkdir -p models/bonsai2-9b
# 1. The 9B weights (2.56 GB)
curl -L -o models/bonsai2-9b/Ternary-Bonsai-2-9B-Q2_0.gguf \
  https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/main/Ternary-Bonsai-2-9B-Q2_0.gguf

# 2. The MTP draft head (137 MB), range-fetched from the MTP GGUF so you don't download all of it
curl -L -r 0-16777215 -o /tmp/mtp-head.bin \
  https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/main/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf
python3 tools/mkmtp9.py /tmp/mtp-head.bin models/bonsai2-9b/bonsai2_9b_mtp_blk32.bin

# 3. Optional: the Neural Engine FFN models (~1.4 GB, first load compiles for ~75 s, then ~1.5 s)
python3.13 -m venv .venv-ane && .venv-ane/bin/pip install coremltools==9.0 numpy
.venv-ane/bin/python bench/ane9/export9.py models/bonsai2-9b/ane
```

The first run builds the repacked `.zbonsai` cache next to the GGUF (a few seconds, bit-verified).

## Run

One prompt:

```sh
./zig-out/bin/local-infer -m models/bonsai2-9b/Ternary-Bonsai-2-9B-Q2_0.gguf \
  --mtp-path models/bonsai2-9b/bonsai2_9b_mtp_blk32.bin --mtp-drafts 3 \
  -p "Write a Zig function that reverses a slice." -n 256
```

Benchmark (same method as the table above; drop `LOCAL_INFER_ANE` for GPU only):

```sh
ALLOW_FULL_MODEL=1 LOCAL_INFER_ANE="$PWD/models/bonsai2-9b/ane" bench/run_safe.sh --need-gb 6 --timeout 300 -- \
  ./zig-out/bin/local-infer -m models/bonsai2-9b/Ternary-Bonsai-2-9B-Q2_0.gguf \
  --bench --bp 512 --bn 32 --bd 0 --reps 3 -c 4096 --no-residency-set
```

OpenAI-compatible server on `http://127.0.0.1:8090/v1` (chat completions, streaming, tool calls, `/health`, `/stats`):

```sh
BONSAI_MODEL=9b tools/bonsai-serve.sh
```

Coding agent (starts the server if needed, stops it on exit):

```sh
ln -s "$PWD/tools/pi-bonsai" /usr/local/bin/pi-bonsai
pi-bonsai                 # 9B, thinking on, 64K context
pi-bonsai --27b           # the 27B
```

`pi` needs a `bonsai` provider in `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "bonsai": {
      "baseUrl": "http://127.0.0.1:8090/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": true },
      "models": [
        { "id": "bonsai-9b", "name": "Ternary Bonsai 2 9B (local)", "reasoning": true, "input": ["text"],
          "contextWindow": 57344, "maxTokens": 4096 },
        { "id": "bonsai-27b", "name": "Ternary Bonsai 2.5 27B (local)", "reasoning": true, "input": ["text"],
          "contextWindow": 16384, "maxTokens": 4096 }
      ]
    }
  }
}
```

## Memory safety on a 16 GB machine

A full 27B process needs ~9 GB; two at once swaps the machine into a hang. `bench/run_safe.sh` takes a global lock, refuses to start without enough free memory, and kills the job if swap grows or memory pressure goes critical. The server runs the engine under it too. See `bench/TESTING.md`.

## Credits

- Models: [Prism ML](https://prismml.com) Ternary Bonsai 2 / 2.5 (Apache-2.0), based on Qwen3.5.
- Reference implementation and baseline: [llama.cpp](https://github.com/ggml-org/llama.cpp).
- Agent-interface ideas: SWE-agent (agent-computer interface), Aider (edit formats), agent-browser and Playwright MCP (browser snapshots with element refs).
- Free search backends used by `web_search`: Exa and Parallel public MCP endpoints, with a DuckDuckGo/Brave fallback.

## License

MIT (see `LICENSE`). The Bonsai model weights are not included and keep their own Apache-2.0 license.
