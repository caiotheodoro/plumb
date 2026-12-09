#!/usr/bin/env python3
"""Manual Hugging Face publication script.

This script is intentionally absent from CI and requires `HF_TOKEN` in the
environment.  It performs network writes only when run explicitly by an
authorized operator.  It was not run in wave 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from hub_check import is_commit_revision, sha256_file, validate_manifest


def upload_commit_oid(info: Any) -> str:
    """Return the immutable commit oid from a locked `upload_file` result.

    The locked `huggingface_hub` 1.27.0 API returns `CommitInfo` for
    `upload_file(..., run_as_future=False)`.  `CommitInfo` inherits from `str`
    for backward compatibility, but its string value is the commit URL; the
    lowercase 40-hex object id is the separate `.oid` attribute.  Fail closed
    for any other shape instead of coercing a URL or querying a mutable head.
    """
    oid = getattr(info, "oid", None)
    if not is_commit_revision(oid):
        raise ValueError("upload_file result did not carry a full lowercase hex commit oid in .oid")
    return oid


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def tracked(path: Path) -> bool:
    return subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def load_plan(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    if data.get("schema") != "plumb.hub_publish_plan/1" or not isinstance(data.get("uploads"), list):
        raise ValueError("plan must be schema plumb.hub_publish_plan/1 with an uploads list")
    for i, u in enumerate(data["uploads"]):
        for key in ("repo", "type", "local", "path"):
            if key not in u:
                raise ValueError(f"uploads[{i}] missing {key}")
    return data["uploads"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="plumb.hub_publish_plan/1 JSON")
    ap.add_argument("--manifest", default="docs/HUB.json")
    ap.add_argument("--yes", action="store_true", help="required acknowledgement for network writes")
    o = ap.parse_args()
    if not os.environ.get("HF_TOKEN"):
        print("REFUSED: HF_TOKEN is absent; never hard-code or write tokens", file=sys.stderr)
        return 2
    if not o.yes:
        print("REFUSED: pass --yes after the owner authorizes Hugging Face writes", file=sys.stderr)
        return 2
    try:
        uploads = load_plan(Path(o.plan))
    except Exception as exc:
        print(f"invalid publication plan: {exc}", file=sys.stderr)
        return 2
    try:
        from huggingface_hub import HfApi
    except Exception as exc:  # pragma: no cover - operator environment only
        print(f"huggingface_hub is unavailable: {exc}", file=sys.stderr)
        return 2

    api = HfApi()  # token comes only from HF_TOKEN in the environment.
    objects = []
    head = git_head()
    for u in uploads:
        local = Path(u["local"])
        if not local.exists():
            print(f"REFUSED: missing local upload file {local}", file=sys.stderr)
            return 2
        info = api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=u["path"],
            repo_id=u["repo"],
            repo_type=u["type"],
            commit_message=f"plumb {u['path']} from {head}",
        )
        try:
            revision = upload_commit_oid(info)
        except ValueError as exc:
            print(f"ERROR: upload returned no usable pinned commit revision for {u['path']}: {exc}", file=sys.stderr)
            return 1
        entry = {
            "repo": u["repo"],
            "type": u["type"],
            "path": u["path"],
            "revision": revision,
            "sha256": sha256_file(local),
        }
        if tracked(local):
            entry["source"] = str(local)
        else:
            entry["generated_by"] = u.get("generated_by", "operator-supplied generated file")
        objects.append(entry)

    manifest = {"schema": "plumb.hub/1", "objects": objects, "writeups": []}
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    errors = validate_manifest(manifest, base=root)
    if errors:
        print("ERROR: newly written manifest would be invalid: " + "; ".join(errors), file=sys.stderr)
        return 1
    out = Path(o.manifest)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}; inspect, commit, and then run hub-check read-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
