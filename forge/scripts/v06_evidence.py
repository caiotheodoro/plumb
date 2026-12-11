#!/usr/bin/env python3
"""Self-contained raw-evidence preservation and verification for v0.6.

The 20,000 structured task rows and generation metadata rows are compact raw
measurement inputs, so they are committed in one deterministic tar.xz bundle.
The 2,000 model-frame PNGs are not committed: they are deterministic renderer
outputs. This verifier regenerates every frame PNG from the committed raw task
rows and checks exact PNG bytes (sha256 and size) against the preservation
manifest. Public multi-GB model weights remain external hash-pinned inputs and
are never needed by this verifier.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Verification is against the immutable frozen-code tag, never against whatever
# mutable v0.6 implementation happens to be in the working tree.  Materialize
# the tag with git itself, put that source first on sys.path before any
# plumb_forge import, and keep the temporary directory alive for the process.
# This uses no network and does not rerun inference or measurement.
FROZEN_CODE_TAG = "v06-frozen-code"
_FROZEN_TMP = tempfile.TemporaryDirectory(prefix="plumb-v06-frozen-")
_archive = subprocess.check_output(
    ["git", "archive", FROZEN_CODE_TAG, "forge/src/plumb_forge"], cwd=ROOT
)
with tarfile.open(fileobj=io.BytesIO(_archive), mode="r:") as _tf:
    _tf.extractall(_FROZEN_TMP.name, filter="data")
sys.path.insert(0, str(Path(_FROZEN_TMP.name) / "forge" / "src"))
ART = ROOT / "artifacts" / "v06"
EVIDENCE = ART / "evidence"
ARCHIVE = EVIDENCE / "raw_audit_tasks_meta_v06.tar.xz"
MANIFEST = EVIDENCE / "evidence_manifest.json"
VERIFY_LOG = EVIDENCE / "evidence_verification.json"

from plumb_forge.schema import Task  # noqa: E402
from plumb_forge.v06_render import render_packet  # noqa: E402


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def source_files() -> list[Path]:
    out = []
    for sub in ("tasks", "meta"):
        out.extend(sorted((ART / sub).glob("seed*.jsonl")))
    return out


def add_bytes_deterministic(tar: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def build() -> dict:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    files = source_files()
    if len(files) != 40:
        raise RuntimeError(f"expected 40 task/meta raw files, found {len(files)}")
    entries = []
    with ARCHIVE.open("wb") as raw:
        with tarfile.open(fileobj=raw, mode="w:xz", preset=6) as tar:
            for path in files:
                data = path.read_bytes()
                rel = path.relative_to(ART).as_posix()
                entries.append({"path": rel, "bytes": len(data), "sha256": sha_bytes(data)})
                add_bytes_deterministic(tar, rel, data)
    png_entries = []
    image_root = ART / "model_images"
    for path in sorted(image_root.glob("seed*/*/page*.png")):
        data = path.read_bytes()
        rel = path.relative_to(ROOT).as_posix()
        png_entries.append({"path": rel, "bytes": len(data), "png_sha256": sha_bytes(data)})
    if len(png_entries) != 2000:
        raise RuntimeError(f"expected 2000 model-frame PNG files, found {len(png_entries)}")
    font_entries = []
    for path in sorted((ART / "fonts").glob("*.ttf")):
        data = path.read_bytes()
        font_entries.append({"path": path.relative_to(ROOT).as_posix(), "bytes": len(data), "sha256": sha_bytes(data)})
    if len(font_entries) != 2:
        raise RuntimeError("expected both committed DejaVu font files")
    obj = {
        "schema": "plumb.v06_evidence_manifest/1",
        "created_at_utc": utcnow(),
        "code_commit_at_creation": git_commit(),
        "protocol_version": "v06-scan-r1",
        "benchmark_version": "0.6",
        "artifact_policy": {
            "committed_raw_evidence": "All 20,000 structured task rows and all 20,000 generation metadata rows are preserved byte-for-byte in raw_audit_tasks_meta_v06.tar.xz. They are raw measurement inputs and cannot be regenerated from the tracked summaries alone without trusting generation code.",
            "deterministically_regenerated_evidence": "The 2,000 model-frame PNGs are deterministic renderer outputs. They are not committed; verification regenerates every PNG from the committed task rows and requires exact sha256 and byte-size equality with this manifest. Both compressed PNG bytes and decoded raw-pixel hashes are checked. The two exact DejaVu font files are committed because they are small rendering inputs; the renderer uses the original system file when present and the identical committed copy otherwise.",
            "external_inputs": "Multi-GB public model weights and the llama.cpp build are not committed. They are pinned by exact public revision/hash/byte count in freeze.json and are irrelevant to this no-model-inference verification path.",
            "forbidden_substitution": "A missing file, hash mismatch, size mismatch, or renderer nondeterminism is verification failure; no artifact may be reconstructed loosely or silently omitted.",
        },
        "archive": {
            "path": ARCHIVE.relative_to(ROOT).as_posix(),
            "bytes": ARCHIVE.stat().st_size,
            "sha256": sha_file(ARCHIVE),
            "format": "deterministic tar.xz; tar metadata uid/gid/mtime zeroed; xz preset 6",
            "file_count": len(entries),
        },
        "raw_task_meta_files": entries,
        "font_files": font_entries,
        "model_frame_png_files": png_entries,
        "model_frame_jsonl": {
            "path": "artifacts/v06/model_frame.jsonl",
            "bytes": (ART / "model_frame.jsonl").stat().st_size,
            "sha256": sha_file(ART / "model_frame.jsonl"),
        },
    }
    MANIFEST.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    return obj


def read_archive_rows(manifest: dict) -> tuple[dict[str, Task], dict]:
    """Verify archive bytes while loading tasks. Returns tasks and file digests."""
    expected = {x["path"]: x for x in manifest["raw_task_meta_files"]}
    seen = {}
    tasks = {}
    with ARCHIVE.open("rb") as f:
        with tarfile.open(fileobj=f, mode="r:xz") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            if sorted(m.name for m in members) != sorted(expected):
                raise RuntimeError("archive member names do not exactly match manifest")
            for member in members:
                data = tar.extractfile(member).read()
                exp = expected[member.name]
                if len(data) != exp["bytes"] or sha_bytes(data) != exp["sha256"]:
                    raise RuntimeError(f"raw evidence byte mismatch: {member.name}")
                seen[member.name] = True
                if member.name.startswith("tasks/"):
                    for line in data.decode().splitlines():
                        if line.strip():
                            t = Task.model_validate(json.loads(line))
                            tasks[t.task_id] = t
    return tasks, seen


def extract() -> dict:
    """Extract raw task/meta rows into the ignored workspace paths.

    Extraction is deterministic and hash-checked. The extracted files are a
    convenience for rerunning oracle/leak stages; the committed tar.xz remains
    the immutable raw evidence of record.
    """
    manifest = json.loads(MANIFEST.read_text())
    expected = {x["path"]: x for x in manifest["raw_task_meta_files"]}
    written = []
    with ARCHIVE.open("rb") as f:
        with tarfile.open(fileobj=f, mode="r:xz") as tar:
            for member in tar.getmembers():
                if not member.isfile() or member.name not in expected:
                    continue
                data = tar.extractfile(member).read()
                exp = expected[member.name]
                if len(data) != exp["bytes"] or sha_bytes(data) != exp["sha256"]:
                    raise RuntimeError(f"archive byte mismatch before extract: {member.name}")
                dest = ART / member.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                written.append(member.name)
    return {"extracted_files": len(written), "hash_checked": True, "output_root": "artifacts/v06"}


def verify(write_log: bool = True) -> dict:
    started_wall = time.time()
    started_cpu = time.process_time()
    if not MANIFEST.exists() or not ARCHIVE.exists():
        raise RuntimeError("evidence manifest/archive missing; run v06_evidence.py build in the production evidence tree once, then commit both")
    manifest = json.loads(MANIFEST.read_text())
    archive_actual = {"bytes": ARCHIVE.stat().st_size, "sha256": sha_file(ARCHIVE)}
    archive_ok = (archive_actual["bytes"] == manifest["archive"]["bytes"] and
                  archive_actual["sha256"] == manifest["archive"]["sha256"])
    if not archive_ok:
        raise RuntimeError(f"archive hash/size mismatch: {archive_actual}")
    tasks, _ = read_archive_rows(manifest)
    frame_path = ART / "model_frame.jsonl"
    frame_actual = {"bytes": frame_path.stat().st_size, "sha256": sha_file(frame_path)}
    frame_ok = frame_actual == {"bytes": manifest["model_frame_jsonl"]["bytes"],
                                "sha256": manifest["model_frame_jsonl"]["sha256"]}
    if not frame_ok:
        raise RuntimeError(f"model_frame.jsonl hash/size mismatch: {frame_actual}")
    frame_rows = [json.loads(x) for x in frame_path.read_text().splitlines() if x.strip()]
    font_mismatches = []
    for exp in manifest.get("font_files", []):
        p = ROOT / exp["path"]
        if (not p.exists() or p.stat().st_size != exp["bytes"] or sha_file(p) != exp["sha256"]):
            font_mismatches.append(exp["path"])
    if font_mismatches:
        raise RuntimeError(f"committed font hash/size mismatch: {font_mismatches}")
    expected_png = {x["path"]: x for x in manifest["model_frame_png_files"]}
    checked = 0
    raw_mismatches = []
    png_mismatches = []
    missing_tasks = []
    for fr in frame_rows:
        task = tasks.get(fr["task_id"])
        if task is None:
            missing_tasks.append(fr["task_id"])
            continue
        packet = render_packet(task)
        if packet.raw_sha256 != fr["image_sha256"]:
            raw_mismatches.append(fr["task_id"])
        combined = hashlib.sha256("".join(packet.raw_sha256).encode()).hexdigest()
        if combined != fr["combined_image_sha256"] or combined != fr["generation_image_sha256"]:
            raw_mismatches.append(fr["task_id"] + ":combined")
        for rel, png in zip(fr["image_paths"], packet.pngs):
            exp = expected_png.get(rel)
            if exp is None or len(png) != exp["bytes"] or sha_bytes(png) != exp["png_sha256"]:
                png_mismatches.append(rel)
            checked += 1
    result = {
        "schema": "plumb.v06_evidence_verification/1",
        "created_at_utc": utcnow(),
        "code_commit_at_verification": git_commit(),
        "archive": {**manifest["archive"], "verified_exact": archive_ok},
        "raw_task_meta_files_verified": len(manifest["raw_task_meta_files"]),
        "font_files_verified": len(manifest.get("font_files", [])),
        "tasks_loaded": len(tasks),
        "model_frame": {**manifest["model_frame_jsonl"], "verified_exact": frame_ok, "rows": len(frame_rows)},
        "regenerated_pngs_checked": checked,
        "regenerated_png_exact_byte_mismatches": len(png_mismatches),
        "decoded_raw_pixel_mismatches": len(set(raw_mismatches)),
        "missing_frame_tasks": len(missing_tasks),
        "verification_pass": (archive_ok and frame_ok and len(tasks) == 20000 and
                              len(frame_rows) == 400 and checked == 2000 and
                              not png_mismatches and not raw_mismatches and not missing_tasks),
        "wall_seconds": time.time() - started_wall,
        "cpu_seconds": time.process_time() - started_cpu,
        "uses_network": False,
        "uses_model_inference": False,
        "uses_untracked_production_artifacts": False,
        "mismatch_examples": {"png": png_mismatches[:5], "raw_pixel": sorted(set(raw_mismatches))[:5], "missing_tasks": missing_tasks[:5]},
    }
    if write_log:
        VERIFY_LOG.parent.mkdir(parents=True, exist_ok=True)
        VERIFY_LOG.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not result["verification_pass"]:
        raise RuntimeError("evidence verification failed; see evidence_verification.json")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("extract")
    p = sub.add_parser("verify")
    p.add_argument("--no-log", action="store_true")
    args = ap.parse_args()
    if args.cmd == "build":
        obj = build()
    elif args.cmd == "extract":
        obj = extract()
    else:
        obj = verify(write_log=not args.no_log)
    print(json.dumps(obj if args.cmd != "build" else obj["archive"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
