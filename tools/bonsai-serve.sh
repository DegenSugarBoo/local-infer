#!/bin/bash
# Start the local Bonsai 27B OpenAI-compatible server for pi (http://127.0.0.1:8090/v1).
#   tools/bonsai-serve.sh            # ctx 16384, low reasoning effort
#   BONSAI_CTX=8192 BONSAI_REASONING=medium tools/bonsai-serve.sh
#   BONSAI_UNCENSORED=0 tools/bonsai-serve.sh      # stock model (default is OrcaBonsai uncensored)
# The engine runs under bench/run_safe.sh: it is killed if swap grows >512 MB or memory pressure
# goes critical, so the Mac cannot hang. Close other big apps first (needs ~9 GB free at ctx 16384, ~8.5 GB at 8192).
cd "$(dirname "$0")/.." || exit 1
export BONSAI_REASONING="${BONSAI_REASONING:-low}"
# Default BONSAI_UNCENSORED=1: OrcaBonsai2.5 refusal-direction ablation (BONSAI_UNCENSORED=0 for stock) (Continuum-AI-Corp, Apache-2.0).
# Same weights; the engine projects one direction out of all 129 residual writes at run time.
# BONSAI_ABLATE_ALPHA (default 1.0) sets the strength; it gets its own prompt-state cache.
# BONSAI_MODEL=9b runs Ternary Bonsai 2 9B on the same engine (the refusal direction is 27B-only, so no ablation).
if [ "${BONSAI_MODEL:-27b}" = "9b" ]; then
  export BONSAI_UNCENSORED=0
  export BONSAI_CACHE="${BONSAI_CACHE:-$HOME/.cache/bonsai-state-9b}"
  # 9B: KV is only 32 KB/token (8 attention layers), so 64K fits (~6.8 GB with the ANE). pi compacts at ~53K.
  export BONSAI_CTX="${BONSAI_CTX:-65536}"
  # ANE FFN co-processor for prefill (+37% at 0K, +23% at 16K); BONSAI_ANE=0 turns it off (saves ~2.1 GB).
  # BONSAI_ANE=fast uses lut6_km FFN+Proj models on 512-row chunks (128 GPU / 384 ANE, up to ~458 tok/s @ 0K).
  # Models: bench/ane9/export9.py -> models/bonsai2-9b/ane, or export9_fast.py + export9_proj_fast.py -> models/bonsai2-9b/ane-lut6.
  if [ "${BONSAI_ANE:-1}" = "fast" ] && [ -d models/bonsai2-9b/ane-lut6 ]; then
    export LOCAL_INFER_ANE="$PWD/models/bonsai2-9b/ane-lut6"
    export LOCAL_INFER_PCHUNK="${LOCAL_INFER_PCHUNK:-512}"
    export LOCAL_INFER_ANE_ROWS="${LOCAL_INFER_ANE_ROWS:-384}"
  elif [ "${BONSAI_ANE:-1}" = "1" ] && [ -d models/bonsai2-9b/ane ]; then
    export LOCAL_INFER_ANE="$PWD/models/bonsai2-9b/ane"
  fi
fi
if [ "${BONSAI_UNCENSORED:-1}" = "1" ]; then
  export LOCAL_INFER_ABLATE="$PWD/models/orcabonsai-refusal-dir-f32.bin"
  export LOCAL_INFER_ABLATE_ALPHA="${BONSAI_ABLATE_ALPHA:-1.0}"
  export BONSAI_CACHE="${BONSAI_CACHE:-$HOME/.cache/bonsai-state-uncensored}"
fi
export BONSAI_CACHE="${BONSAI_CACHE:-$HOME/.cache/bonsai-state}"
export BONSAI_CTX="${BONSAI_CTX:-16384}"  # 27B default (the 9B branch above sets 65536)
export BONSAI_PORT="${BONSAI_PORT:-8090}"
[ -x zig-out/bin/local-infer ] || zig build -Doptimize=ReleaseFast || exit 1
exec python3 tools/bonsai_server.py
