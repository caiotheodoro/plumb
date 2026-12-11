"""Provenance-carrying immutable OCR TSV fixture loader (R46)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ocr"
MANIFEST = FIXTURE_DIR / "manifest.json"
REQUIRED_TOP_LEVEL = {
    "schema",
    "input_png_sha256",
    "generating_host",
    "engine",
    "argv",
    "upscale",
    "psm",
    "raw_tsv",
    "raw_tsv_sha256",
    "expected_parse",
}
REQUIRED_HOST = {"platform", "system", "machine", "python_version", "pillow_version", "collected_utc"}
REQUIRED_ENGINE = {"tesseract_version", "leptonica_version", "tesseract_sha256", "eng_traineddata_sha256"}


class FixtureError(ValueError):
    """A fixture is malformed, ungoverned, missing, or tampered."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_manifest(manifest_path: Path = MANIFEST) -> dict[str, str]:
    try:
        obj = json.loads(manifest_path.read_text())
    except Exception as exc:
        raise FixtureError(f"fixture manifest unreadable: {exc}") from exc
    if obj.get("schema") != "plumb-ocr-fixture-manifest-v1" or not isinstance(obj.get("sha256"), dict):
        raise FixtureError("fixture manifest schema invalid")
    return obj["sha256"]


def load_fixture(name: str, fixture_dir: Path = FIXTURE_DIR) -> dict[str, Any]:
    """Load a governed fixture after exact byte and embedded-provenance checks."""
    if not name.endswith(".json") or "/" in name or ".." in name:
        raise FixtureError("fixture name must be one governed JSON file")
    path = fixture_dir / name
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise FixtureError(f"fixture missing: {name}") from exc
    manifest = _load_manifest(fixture_dir / "manifest.json")
    if manifest.get(name) != _sha256_bytes(raw):
        raise FixtureError(f"fixture {name} fails governed byte hash")
    try:
        obj = json.loads(raw.decode())
    except Exception as exc:
        raise FixtureError(f"fixture {name} is not JSON") from exc
    if obj.get("schema") != "plumb-ocr-tsv-fixture-v1":
        raise FixtureError("fixture schema invalid")
    missing = REQUIRED_TOP_LEVEL - set(obj)
    if missing:
        raise FixtureError(f"fixture missing required fields: {sorted(missing)}")
    if not isinstance(obj["generating_host"], dict) or REQUIRED_HOST - set(obj["generating_host"]):
        raise FixtureError("fixture generating-host provenance incomplete")
    if not isinstance(obj["engine"], dict) or REQUIRED_ENGINE - set(obj["engine"]):
        raise FixtureError("fixture engine provenance incomplete")
    if not isinstance(obj["argv"], list) or "tsv" not in obj["argv"]:
        raise FixtureError("fixture argv provenance incomplete")
    if not isinstance(obj["raw_tsv"], str) or _sha256_bytes(obj["raw_tsv"].encode()) != obj["raw_tsv_sha256"]:
        raise FixtureError("fixture raw TSV hash mismatch")
    for key in ("input_png_sha256", "raw_tsv_sha256"):
        value = obj[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise FixtureError(f"fixture {key} is not a lowercase sha256")
    if not isinstance(obj["expected_parse"], dict):
        raise FixtureError("fixture expected parser outcome missing")
    return obj
