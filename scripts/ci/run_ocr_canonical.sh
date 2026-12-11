#!/usr/bin/env bash
set -euo pipefail
IMAGE=${1:-plumb-ocr-canonical:r46}
args=(docker run --rm --platform linux/amd64
  -e PLUMB_CANONICAL_OCR=1
  -e PLUMB_REQUIRE_CANONICAL_OCR=1
  -e PLUMB_OCI_IMAGE_DIGEST=sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd)
if [[ -n "${PLUMB_OCR_DIAG_HOST_DIR:-}" ]]; then
  mkdir -p "$PLUMB_OCR_DIAG_HOST_DIR"
  args+=(-e PLUMB_OCR_DIAG_DIR=/ocr-diagnostics -v "$PLUMB_OCR_DIAG_HOST_DIR:/ocr-diagnostics")
fi
args+=("$IMAGE" /bin/bash -lc "/usr/local/bin/uv run --extra dev python -m plumb_eval.ocr_environment && /usr/local/bin/uv run --extra dev python -m pytest -q tests/test_ocr_parse.py")
exec "${args[@]}"
