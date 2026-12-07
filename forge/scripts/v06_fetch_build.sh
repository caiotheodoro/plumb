#!/usr/bin/env bash
# Fetch pinned public model artifacts and build the pinned local llama.cpp
# runtime. No secrets, paid APIs, GPU, or network inference endpoints.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ART="$ROOT/artifacts/v06"
MODELDIR="$ART/models"
LLDIR="$ART/llama.cpp"
mkdir -p "$MODELDIR"
REV=5037fcf163dd95d1e41d1974465f0898ed108ca2
BASE="https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/$REV"
fetch() {
  local name="$1" sha="$2"
  local out="$MODELDIR/$name"
  if [ ! -f "$out" ]; then
    echo "downloading $name" >&2
    curl -L --fail --retry 3 -o "$out.part" "$BASE/$name"
    mv "$out.part" "$out"
  fi
  echo "$sha  $out" | sha256sum -c -
}
fetch "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf" "d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12"
fetch "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf" "980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904"

if [ ! -d "$LLDIR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$LLDIR"
fi
git -C "$LLDIR" fetch --tags origin
git -C "$LLDIR" checkout 1579b02545274244eb159d204218d8dfab37baf0
mkdir -p "$LLDIR/build-v06"
cmake -S "$LLDIR" -B "$LLDIR/build-v06" -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build "$LLDIR/build-v06" --target llama-server -j 2
BIN="$LLDIR/build-v06/bin/llama-server"
if [ ! -x "$BIN" ]; then
  BIN="$(find "$LLDIR/build-v06" -name llama-server -type f -perm -111 | head -1)"
fi
sha256sum "$BIN" | tee "$ART/llama-server.sha256"
printf 'binary=%s\n' "$BIN" | tee "$ART/llama-server.path"
(cd "$ROOT/forge" && uv run --extra dev python ../forge/scripts/v06_record_runtime.py "$BIN")
