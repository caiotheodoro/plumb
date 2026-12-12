from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def tracked(path: str) -> bool:
    return subprocess.run(["git", "ls-files", "--error-unmatch", path], cwd=ROOT,
                          capture_output=True).returncode == 0


def test_front_doors_are_tracked():
    assert tracked("AGENTS.md") or (ROOT / "AGENTS.md").exists()
    assert tracked("llms.txt") or (ROOT / "llms.txt").exists()


def test_paths_named_in_front_doors_exist():
    for name in ("AGENTS.md", "llms.txt"):
        text = (ROOT / name).read_text()
        for path in re.findall(r"(?:\(|`)([A-Za-z0-9_./-]+\.(?:md|json|txt))(?:\)|`)", text):
            if path.startswith("README.md#"):
                path = "README.md"
            assert (ROOT / path).exists(), (name, path)


def test_llms_links_required_orientation_documents():
    text = (ROOT / "llms.txt").read_text()
    for path in (
        "README.md#status",
        "docs/CLAIMS.json",
        "docs/PLAN-STATUS.md",
        "docs/DECISIONS_INDEX.md",
        "CONTRACTS.md",
        "docs/RED-TEAM.md",
        "docs/RELATED_WORK.md",
        "docs/STAKES.md",
    ):
        assert path in text


def test_agents_presents_reproduce_as_current_command():
    text = (ROOT / "AGENTS.md").read_text()
    assert "\nmake reproduce\n" in text
    assert "after the engineering/repro branch lands" not in text
