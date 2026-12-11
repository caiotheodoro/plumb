"""Bounded failure-only OCR diagnostics outside the repository (R46).

These files are boundary evidence after a failure. They are never test input,
never gold input, and never part of pass/fail control flow.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

from plumb_eval.ocr_environment import instrument_fingerprint
from plumb_eval.ocr_parse import OCR_CONFIGS, _tesseract_tsv, tesseract_argv

MAX_SCANS = 4
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024
ALLOWED_NAMES = {"scan.png", "provenance.json", "manifest.json"} | {
    f"psm-{psm}.upscale-{upscale}.tsv" for upscale, psm in OCR_CONFIGS
}


def _write_bounded(path: Path, data: bytes, budget: list[int]) -> str:
    if len(data) > MAX_FILE_BYTES or len(data) > budget[0]:
        raise ValueError("diagnostic artifact exceeds bounded size policy")
    path.write_bytes(data)
    budget[0] -= len(data)
    return hashlib.sha256(data).hexdigest()


def write_failure_diagnostics(png: bytes, out_dir: str | os.PathLike[str], scan_index: int = 0) -> Path:
    """Write one bounded failing-scan diagnostic bundle and return its path.

    The caller must already have a failure. This helper does not inspect gold,
    change parser behavior, retry OCR for credit, or report success/failure.
    """
    if scan_index < 0 or scan_index >= MAX_SCANS:
        raise ValueError(f"diagnostic scan index outside bound 0..{MAX_SCANS - 1}")
    root = Path(out_dir).resolve()
    candidates = [Path.cwd().resolve(), *Path.cwd().resolve().parents,
                  Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
    repo = Path.cwd().resolve()
    for candidate in candidates:
        if (candidate / "eval").is_dir() and (candidate / "docs" / "OCR_SUPPORT_MATRIX.md").is_file():
            repo = candidate
            break
    if root == repo or repo in root.parents:
        raise ValueError("OCR diagnostics must be written outside the repository")
    bundle = root / f"scan-{scan_index}"
    bundle.mkdir(parents=True, exist_ok=False)
    budget = [MAX_TOTAL_BYTES]
    hashes: dict[str, str] = {}
    hashes["scan.png"] = _write_bounded(bundle / "scan.png", png, budget)
    provenance = {
        "purpose": "failure-only-ocr-boundary-diagnostic",
        "platform": platform.platform(),
        "fingerprint": instrument_fingerprint(),
        "ocr_configs": [list(c) for c in OCR_CONFIGS],
        "argv_template": tesseract_argv("tesseract", "{psm}"),
    }
    for upscale, psm in OCR_CONFIGS:
        name = f"psm-{psm}.upscale-{upscale}.tsv"
        if name not in ALLOWED_NAMES:
            raise AssertionError("diagnostic writer escaped its allowlist")
        try:
            data = _tesseract_tsv(png, upscale, psm).encode()
        except Exception as exc:
            data = json.dumps({"error": type(exc).__name__, "message": str(exc)[:500]}).encode()
        hashes[name] = _write_bounded(bundle / name, data, budget)
    pdata = json.dumps(provenance, sort_keys=True, indent=2).encode()
    hashes["provenance.json"] = _write_bounded(bundle / "provenance.json", pdata, budget)
    manifest = {
        "schema": "plumb-ocr-diagnostic-manifest-v1",
        "sha256": hashes,
        "max_scans": MAX_SCANS,
        "max_file_bytes": MAX_FILE_BYTES,
        "max_total_bytes": MAX_TOTAL_BYTES,
        "git_head": (repo / ".plumb-git-head").read_text().strip()
        if (repo / ".plumb-git-head").is_file() else "unavailable-in-runtime-image",
    }
    _write_bounded(bundle / "manifest.json", json.dumps(manifest, sort_keys=True, indent=2).encode(), budget)
    return bundle
