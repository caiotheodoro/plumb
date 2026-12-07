#!/usr/bin/env python3
"""Record pinned llama.cpp runtime-build provenance with the common artifact schema."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "v06"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash() -> str:
    files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    h = hashlib.sha256()
    for name in sorted(files):
        p = ROOT / name
        if p.is_file():
            h.update(name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def main() -> int:
    binary = Path(sys.argv[1]) if len(sys.argv) > 1 else ART / "llama.cpp" / "build-v06" / "bin" / "llama-server"
    if not binary.exists():
        raise SystemExit(f"binary missing: {binary}")
    ll = ART / "llama.cpp"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ll, text=True).strip() if (ll / ".git").exists() else None
    compiler = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    cmake = subprocess.check_output(["cmake", "--version"], text=True).splitlines()[0]
    obj = {
        "schema": "plumb.v06_runtime_build/1",
        "protocol_version": "v06-scan-r1",
        "benchmark_version": "0.6",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_tree_sha256": tree_hash(),
        "deviations": [],
        "binary_path": str(binary),
        "binary_sha256": sha(binary),
        "binary_bytes": binary.stat().st_size,
        "llama_cpp_commit": commit,
        "compiler": compiler,
        "cmake": cmake,
        "configure": "cmake -S llama.cpp -B build-v06 -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF",
        "build": "cmake --build build-v06 --target llama-server -j 2",
        "build_type": "Release",
        "platform": platform.platform(),
        "gpu_used": False,
        "paid_api_usd": 0.0,
    }
    out = ART / "runtime_build.json"
    out.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"wrote": str(out), "binary_sha256": obj["binary_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
