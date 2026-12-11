"""Canonical OCR instrument environment boundary (R46).

Live render+OCR+parse evidence is defined only inside one pinned linux/amd64
OCI runtime. Native host OCR may be useful diagnostically, but it is never an
evidence substitute: callers that make evidence must use
``assert_canonical_environment`` and propagate its refusal.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

CANONICAL_OS = "linux"
CANONICAL_ARCH = "x86_64"
CANONICAL_OCI_DIGEST = (
    "sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd"
)
CANONICAL_PYTHON_VERSION = "3.12.16"
CANONICAL_PILLOW_VERSION = "12.3.0"
CANONICAL_TESSERACT_VERSION = "tesseract 5.5.0"
CANONICAL_LEPTONICA_VERSION = "leptonica-1.86.0"
CANONICAL_TESSERACT_SHA256 = "644efa639b77a21b1096a6ced155112f0c730d05c7db871d52f4b2eb16bdf42a"
CANONICAL_ENG_TRAINEDDATA_SHA256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
CANONICAL_LIBTESSERACT_SHA256 = "53b8de203802e1fa28fbea711ea27e8227111cbfc87f27e3392a1b6fa57d00a3"
CANONICAL_LIBLEPTONICA_SHA256 = "34320a35133dfcccf07bab56f64948689afcea16f60783dc5a16536843af96a6"
CANONICAL_PACKAGES = {
    "tesseract-ocr": "5.5.0-1build1",
    "libtesseract5": "5.5.0-1build1",
    "tesseract-ocr-eng": "1:4.1.0-2build1",
}
CANONICAL_ENV_VAR = "PLUMB_CANONICAL_OCR"
CANONICAL_DIGEST_VAR = "PLUMB_OCI_IMAGE_DIGEST"
REQUIRE_CANONICAL_VAR = "PLUMB_REQUIRE_CANONICAL_OCR"


class CanonicalEnvironmentError(RuntimeError):
    """The current runtime may not make live-OCR evidence claims."""


def _sha256_file(path: str | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _first_existing(paths: list[str]) -> str | None:
    return next((p for p in paths if Path(p).exists()), None)


def _dpkg_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for package in CANONICAL_PACKAGES:
        proc = subprocess.run(
            ["dpkg-query", "-W", "-f=${Version}", package],
            capture_output=True,
            check=False,
        )
        out[package] = proc.stdout.decode().strip() if proc.returncode == 0 else None
    return out


def instrument_fingerprint() -> dict[str, object]:
    """Observed OCR instrument fingerprint, including absent/foreign fields."""
    exe = shutil.which("tesseract")
    version_lines: list[str] = []
    if exe is not None:
        proc = subprocess.run([exe, "--version"], capture_output=True, check=False)
        if proc.returncode == 0:
            version_lines = proc.stdout.decode(errors="replace").splitlines()
    traineddata = _first_existing([
        "/usr/share/tesseract-ocr/5/tessdata/eng.traineddata",
        "/usr/share/tessdata/eng.traineddata",
    ])
    libtesseract = _first_existing([
        "/usr/lib/x86_64-linux-gnu/libtesseract.so.5.0.5",
        "/usr/lib/x86_64-linux-gnu/libtesseract.so.5",
    ])
    libleptonica = _first_existing([
        "/usr/lib/x86_64-linux-gnu/libleptonica.so.6",
        "/usr/lib/x86_64-linux-gnu/liblept.so.5.4.3",
    ])
    try:
        import PIL

        pillow_version = PIL.__version__
    except Exception:
        pillow_version = None
    from plumb_eval.ocr_parse import OCR_CONFIGS, TESSERACT_PSM, tesseract_argv
    return {
        "schema": "plumb-ocr-instrument-fingerprint-v1",
        "positive_canonical_marker": os.environ.get(CANONICAL_ENV_VAR) == "1",
        "declared_oci_digest": os.environ.get(CANONICAL_DIGEST_VAR),
        "system": platform.system().lower(),
        "machine": platform.machine().lower(),
        "python_version": platform.python_version(),
        "pillow_version": pillow_version,
        "tesseract_path": exe,
        "tesseract_version": version_lines[0].strip() if version_lines else None,
        "leptonica_version": next(
            (line.strip() for line in version_lines[1:] if "leptonica" in line.lower()),
            None,
        ),
        "tesseract_sha256": _sha256_file(exe),
        "eng_traineddata_path": traineddata,
        "eng_traineddata_sha256": _sha256_file(traineddata),
        "libtesseract_path": libtesseract,
        "libtesseract_sha256": _sha256_file(libtesseract),
        "libleptonica_path": libleptonica,
        "libleptonica_sha256": _sha256_file(libleptonica),
        "tesseract_psm": TESSERACT_PSM,
        "ocr_configs": [list(c) for c in OCR_CONFIGS],
        "argv_template": tesseract_argv("tesseract", "{psm}"),
        "debian_package_versions": _dpkg_versions() if shutil.which("dpkg-query") else {},
    }


def canonical_mismatches(fingerprint: dict[str, object] | None = None) -> list[str]:
    """Exact ways the observed instrument differs from the canonical contract."""
    fp = instrument_fingerprint() if fingerprint is None else fingerprint
    expected: list[tuple[str, object, object]] = [
        ("positive_canonical_marker", True, fp.get("positive_canonical_marker")),
        ("declared_oci_digest", CANONICAL_OCI_DIGEST, fp.get("declared_oci_digest")),
        ("system", CANONICAL_OS, fp.get("system")),
        ("machine", CANONICAL_ARCH, fp.get("machine")),
        ("python_version", CANONICAL_PYTHON_VERSION, fp.get("python_version")),
        ("pillow_version", CANONICAL_PILLOW_VERSION, fp.get("pillow_version")),
        ("tesseract_version", CANONICAL_TESSERACT_VERSION, fp.get("tesseract_version")),
        ("leptonica_version", CANONICAL_LEPTONICA_VERSION, fp.get("leptonica_version")),
        ("tesseract_sha256", CANONICAL_TESSERACT_SHA256, fp.get("tesseract_sha256")),
        ("eng_traineddata_sha256", CANONICAL_ENG_TRAINEDDATA_SHA256, fp.get("eng_traineddata_sha256")),
        ("libtesseract_sha256", CANONICAL_LIBTESSERACT_SHA256, fp.get("libtesseract_sha256")),
        ("libleptonica_sha256", CANONICAL_LIBLEPTONICA_SHA256, fp.get("libleptonica_sha256")),
        ("tesseract_psm", "4", fp.get("tesseract_psm")),
        ("ocr_configs", [[3, "4"], [3, "3"]], fp.get("ocr_configs")),
        ("argv_template", ["tesseract", "stdin", "stdout", "--psm", "{psm}", "tsv"], fp.get("argv_template")),
    ]
    mismatches = [f"{key}: expected {want!r}, got {got!r}" for key, want, got in expected if got != want]
    packages = fp.get("debian_package_versions")
    if isinstance(packages, dict):
        for package, want in CANONICAL_PACKAGES.items():
            got = packages.get(package)
            if got != want:
                mismatches.append(f"debian_package_versions.{package}: expected {want!r}, got {got!r}")
    else:
        mismatches.append("debian_package_versions: expected dict, got none")
    return mismatches


def assert_canonical_environment() -> dict[str, object]:
    """Return the observed fingerprint or refuse live-OCR evidence.

    Refusal is deliberately positive-contract based: even a host that resembles
    the canonical stack may not claim evidence without the canonical marker and
    declared OCI digest emitted by the pinned image recipe.
    """
    fp = instrument_fingerprint()
    mismatches = canonical_mismatches(fp)
    if mismatches:
        raise CanonicalEnvironmentError(
            "not the canonical OCR evidence environment; no live-OCR evidence claim is permitted: "
            + "; ".join(mismatches)
        )
    return fp


def canonical_required() -> bool:
    return os.environ.get(REQUIRE_CANONICAL_VAR) == "1"


def support_lane() -> str:
    """Truthful support-matrix lane for the current host."""
    try:
        assert_canonical_environment()
    except CanonicalEnvironmentError:
        system = platform.system().lower()
        if system == "darwin":
            return "unsupported-macos-native-ocr"
        if system == "linux":
            return "diagnostic-native-linux-ocr"
        return "unsupported-native-ocr"
    return "canonical-evidence"


if __name__ == "__main__":
    print(json.dumps(assert_canonical_environment(), sort_keys=True, indent=2))
