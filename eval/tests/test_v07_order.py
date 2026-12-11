"""Ordering guard for the future v0.7 freeze/evidence boundary.

Prefreeze, this test proves no evidence exists while the pushed-tag boundary is
absent.  After a real tag and legitimate evidence land, it enforces ancestry.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _first_commit(path: str) -> str:
    out = subprocess.check_output(
        ["git", "log", "--diff-filter=A", "--format=%H", "--", path],
        cwd=ROOT, text=True,
    )
    commits = out.split()
    if not commits:
        raise AssertionError(f"{path} has no adding commit")
    return commits[-1]


def test_freeze_tag_precedes_every_v07_result():
    tag = subprocess.run(["git", "cat-file", "-t", "v07-freeze"], cwd=ROOT,
                         text=True, capture_output=True, check=False)
    paths = (
        "artifacts/v07/freeze.json", "artifacts/v07/seeds.json",
        "docs/artifacts/v07/MANIFEST.json", "docs/artifacts/v07/rows",
        "docs/V07_PAIRED.json",
    )
    if tag.returncode != 0:
        forbidden = paths + (
            "artifacts/v07/pilot.json", "forge/data/v07", "curriculum/adapters/v07",
        )
        for path in forbidden:
            assert not (ROOT / path).exists(), f"v0.7 evidence exists before v07-freeze: {path}"
        return
    assert tag.stdout.strip() == "tag"
    for path in paths:
        if (ROOT / path).exists():
            subprocess.check_call(
                ["git", "merge-base", "--is-ancestor", "v07-freeze", _first_commit(path)], cwd=ROOT,
            )
