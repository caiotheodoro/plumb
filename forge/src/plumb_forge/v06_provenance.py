"""Exact source-provenance helpers for v0.6 corrective artifacts."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_text(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def head_commit() -> str:
    return git_text(["rev-parse", "HEAD"])


def head_tree() -> str:
    return git_text(["rev-parse", "HEAD^{tree}"])


def working_tree_hash() -> str:
    """Hash tracked-file names and working-tree bytes.

    This is an observed working-tree fingerprint, not a git object identity. It
    is retained only as an audit hint; corrective artifacts use the git tree
    hash below as their common code_tree_sha256 value.
    """
    files = git_text(["ls-files"]).splitlines()
    h = hashlib.sha256()
    for name in sorted(files):
        p = ROOT / name
        if not p.is_file() or ".venv" in p.parts:
            continue
        h.update(name.encode() + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def tracked_differences_vs_head() -> list[str]:
    out = git_text(["diff", "--name-only", "HEAD"])
    return [x for x in out.splitlines() if x]


def exact_source_provenance(
    *,
    creation_command: str,
    reproduction_commands: list[str],
    regenerated_output_paths: list[str],
    observed_working_tree_file_bytes_sha256: str | None = None,
) -> dict:
    """Describe the post-commit source tree used for a corrective artifact.

    Corrective output files are expected to differ from the cited source commit
    while they are being regenerated. Those declared outputs are excluded from
    the source-input cleanliness check; any other tracked difference means the
    artifact was not created from exactly the cited commit's source tree.
    """
    commit = head_commit()
    tree = head_tree()
    dirty = tracked_differences_vs_head()
    outputs = set(regenerated_output_paths)
    non_output_dirty = [x for x in dirty if x not in outputs]
    return {
        "commit": commit,
        "git_tree_sha256": tree,
        "git_tree_sha256_method": "git rev-parse HEAD^{tree}",
        "post_commit_source_tree": True,
        "creation_command": creation_command,
        "reproduction_commands": reproduction_commands,
        "source_inputs_match_commit": not non_output_dirty,
        "non_output_tracked_differences_at_creation": non_output_dirty,
        "regenerated_output_paths_excluded_from_source_diff": sorted(outputs),
        "tracked_differences_vs_head_at_creation": dirty,
        "observed_working_tree_file_bytes_sha256": observed_working_tree_file_bytes_sha256,
        "observed_working_tree_file_bytes_sha256_algorithm": (
            "SHA-256 over sorted `git ls-files` path names and working-tree bytes "
            "as `path NUL bytes NUL`; audit hint only, not a git object identity"
        ),
        "artifact_output_note": (
            "The artifact was generated after the cited source commit. Output artifacts "
            "may be committed in a successor commit; this provenance identifies the exact "
            "post-commit source/input tree and does not claim that the output artifact was "
            "already present in that tree."
        ),
    }
