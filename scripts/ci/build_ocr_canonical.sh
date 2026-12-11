#!/usr/bin/env bash
set -euo pipefail

# R46 canonical runtime recipe. The OCI base is digest-pinned; Ubuntu OCR
# packages are version-pinned in the Dockerfile; uv and the key Python runtime
# executables/libraries are byte-pinned here; Python package resolution is
# pinned by eval/uv.lock. Repository bytes copied into the image come only
# from `git archive HEAD`, never from a dirty worktree.
ROOT=$(git rev-parse --show-toplevel)
BOOTSTRAP=$(mktemp -d /tmp/plumb-ocr-bootstrap.XXXXXX)
trap 'rm -rf "$BOOTSTRAP"' EXIT
UV_BIN=${PLUMB_CANONICAL_UV_BIN:-$BOOTSTRAP/uv}
PYTHON_HOME=$BOOTSTRAP/python-home
PYTHON_ROOT=$PYTHON_HOME/cpython-3.12.16-linux-x86_64-gnu
EXPECTED_UV_SHA256=bfe31619b549d39d9031cb2cadc5a95d1258efcad746628a3a6212da4ae5dfbf
EXPECTED_PYTHON_SHA256=584e018b4a228c47708e5cd25a415b6192746faa5e31ae7f108cb0cfe7a4716c
EXPECTED_LIBPYTHON_SHA256=09d79ddb5d92d8ca6370a0f93e4eeb285c9fde7be0bdb2e84e2fa87d6738ab7e
IMAGE=${1:-plumb-ocr-canonical:r46}

if [[ ! -x "$UV_BIN" ]]; then
  curl -fsSL https://github.com/astral-sh/uv/releases/download/0.13.10/uv-x86_64-unknown-linux-gnu.tar.gz \
    | tar -xz -C "$BOOTSTRAP" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
fi
actual_uv=$(sha256sum "$UV_BIN" | awk '{print $1}')
if [[ "$actual_uv" != "$EXPECTED_UV_SHA256" ]]; then
  echo "REFUSED: uv binary hash mismatch: $actual_uv" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_ROOT/bin/python3.12" ]]; then
  "$UV_BIN" python install 3.12.16 --install-dir "$PYTHON_HOME" --no-progress >/dev/null
fi
actual_python=$(sha256sum "$PYTHON_ROOT/bin/python3.12" | awk '{print $1}')
actual_libpython=$(sha256sum "$PYTHON_ROOT/lib/libpython3.12.so.1.0" | awk '{print $1}')
if [[ "$actual_python" != "$EXPECTED_PYTHON_SHA256" || "$actual_libpython" != "$EXPECTED_LIBPYTHON_SHA256" ]]; then
  echo "REFUSED: canonical Python runtime hash mismatch: python=$actual_python libpython=$actual_libpython" >&2
  exit 2
fi

ctx=$(mktemp -d /tmp/plumb-ocr-canonical-context.XXXXXX)
trap 'rm -rf "$ctx" "$BOOTSTRAP"' EXIT
mkdir -p "$ctx/runtime" "$ctx/repo"
cp -a "$PYTHON_ROOT" "$ctx/runtime/python"
cp -a "$UV_BIN" "$ctx/runtime/uv"
chmod 0755 "$ctx/runtime/uv"
git -C "$ROOT" archive HEAD | tar -x -C "$ctx/repo"
git -C "$ROOT" rev-parse HEAD > "$ctx/repo/.plumb-git-head"
docker build --platform linux/amd64 -f "$ROOT/oci/ocr-canonical/Dockerfile" -t "$IMAGE" "$ctx"
