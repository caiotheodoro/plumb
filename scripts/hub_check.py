#!/usr/bin/env python3
"""Read-only Hugging Face manifest checker.

Network use is opt-in by running this script against a real `docs/HUB.json`.
Tests use local fixture files only.  The checker never writes to the Hub and
never uses a token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REQUIRED_OBJECT_KEYS = {"repo", "type", "path", "revision", "sha256"}
VALID_TYPES = {"dataset", "model", "space"}
COMMIT_REVISION_RE = re.compile(r"[0-9a-f]{40}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")


def is_commit_revision(value: Any) -> bool:
    """True only for a full lowercase hex git commit object id.

    Hugging Face revisions can also be branch names or refs, but those are
    mutable and therefore forbidden in this manifest schema.
    """
    return isinstance(value, str) and COMMIT_REVISION_RE.fullmatch(value) is not None


def is_sha256_hex(value: Any) -> bool:
    """True only for a lowercase hexadecimal SHA-256 digest."""
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    errors = validate_manifest(data, base=path.parent.parent if path.parent.name == "docs" else Path.cwd())
    if errors:
        raise ValueError("; ".join(errors))
    return data


def validate_manifest(data: dict[str, Any], *, base: Path) -> list[str]:
    """Validate schema and offline source-file digests.

    ``source`` is allowed only for tracked text/card files that should exist in
    the checkout.  Generated data files must carry ``generated_by`` instead.
    """
    errors: list[str] = []
    if data.get("schema") != "plumb.hub/1":
        errors.append("schema must be plumb.hub/1")
    objects = data.get("objects")
    if not isinstance(objects, list) or not objects:
        errors.append("objects must be a non-empty list")
        return errors
    seen: set[tuple[str, str, str]] = set()
    for i, obj in enumerate(objects):
        label = f"objects[{i}]"
        if not isinstance(obj, dict):
            errors.append(f"{label} must be an object")
            continue
        missing = REQUIRED_OBJECT_KEYS - set(obj)
        if missing:
            errors.append(f"{label} missing {sorted(missing)}")
            continue
        if obj["type"] not in VALID_TYPES:
            errors.append(f"{label}.type must be one of {sorted(VALID_TYPES)}")
        if not is_commit_revision(obj["revision"]):
            errors.append(f"{label}.revision must be a full lowercase hex commit sha (40 characters)")
        if not is_sha256_hex(obj["sha256"]):
            errors.append(f"{label}.sha256 must be 64 lowercase hex characters")
        key = (obj["repo"], obj["type"], obj["path"])
        if key in seen:
            errors.append(f"{label} duplicates repo/type/path {key}")
        seen.add(key)
        source = obj.get("source")
        generated_by = obj.get("generated_by")
        if source and generated_by:
            errors.append(f"{label} may carry source or generated_by, not both")
        if source:
            src = (base / source).resolve()
            try:
                src.relative_to(base.resolve())
            except ValueError:
                errors.append(f"{label}.source escapes the repository")
                continue
            if not src.exists():
                errors.append(f"{label}.source does not exist: {source}")
            elif sha256_file(src) != obj["sha256"]:
                errors.append(f"{label}.source sha256 differs from manifest: {source}")
        elif not generated_by:
            errors.append(f"{label} needs source or generated_by provenance")
    return errors


def check_local_objects(data: dict[str, Any], local_root: Path) -> list[str]:
    """Compare manifest entries with files in a local fixture/download root.

    The local root layout is ``<type>/<repo-with-underscores>/<path>`` and is
    used only by tests or an operator who has already downloaded pinned files.
    """
    errors = []
    for obj in data["objects"]:
        p = local_root / obj["type"] / obj["repo"].replace("/", "__") / obj["path"]
        if not p.exists():
            errors.append(f"missing local file for {obj['repo']}:{obj['path']}: {p}")
        elif sha256_file(p) != obj["sha256"]:
            errors.append(f"sha256 mismatch for {obj['repo']}:{obj['path']}")
    return errors


def check_remote_objects(data: dict[str, Any]) -> list[str]:
    """Download each pinned file read-only and compare sha256.

    Imported lazily so offline tests never require `huggingface_hub` or a
    network.  No token is passed or read here.
    """
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # pragma: no cover - depends on operator extra
        return [f"huggingface_hub is unavailable: {exc}"]
    errors = []
    for obj in data["objects"]:
        try:
            p = Path(
                hf_hub_download(
                    obj["repo"],
                    obj["path"],
                    repo_type=obj["type"],
                    revision=obj["revision"],
                )
            )
        except Exception as exc:  # pragma: no cover - network dependent
            errors.append(f"download failed for {obj['repo']}:{obj['path']}: {exc}")
            continue
        if sha256_file(p) != obj["sha256"]:
            errors.append(f"sha256 mismatch for {obj['repo']}:{obj['path']} at pinned revision")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="docs/HUB.json")
    ap.add_argument("--local-root", help="offline fixture/download root; skips network")
    o = ap.parse_args()
    path = Path(o.manifest)
    if not path.exists():
        print(
            "REFUSED: docs/HUB.json does not exist; real Hub revisions and sha256 "
            "must not be invented before an authorized upload/query",
            file=sys.stderr,
        )
        return 2
    try:
        data = load_manifest(path)
    except Exception as exc:
        print(f"invalid manifest: {exc}", file=sys.stderr)
        return 2
    errors = check_local_objects(data, Path(o.local_root)) if o.local_root else check_remote_objects(data)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("OK: Hub manifest entries match their pinned sha256 values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
