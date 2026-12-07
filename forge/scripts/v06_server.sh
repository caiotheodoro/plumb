#!/usr/bin/env bash
# Start the pinned local v0.6 inference server. One process, one sequence,
# four CPU threads, local loopback only.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ART="$ROOT/artifacts/v06"
BIN="$(sed -n 's/^binary=//p' "$ART/llama-server.path")"
exec nice -n 10 "$BIN" \
  --model "$ART/models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf" \
  --mmproj "$ART/models/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf" \
  --host 127.0.0.1 --port 18080 \
  --ctx-size 8192 --threads 4 --parallel 1 \
  --temp 0.0 --top-k 1 --top-p 1.0 --repeat-penalty 1.0 --seed 0
