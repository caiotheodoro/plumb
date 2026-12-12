from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ["README.md", "AGENTS.md", "llms.txt", "CONTRACTS.md", "docs/CLAIMS.json",
         "docs/RED-TEAM.md", "docs/PLAN-STATUS.md", "docs/OUTSIDE_PATHS.json",
         "docs/design/r28/design.md", "docs/design/r28/design-critique.md"]
PATH_RE = re.compile(r"`((?:forge|eval|model|curriculum|docs|scripts|artifacts|runs|hf-cache|CONTRACTS|README|AGENTS|llms)[^`\s]*)`")


def tracked() -> set[str]:
    return set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())


def outside_paths() -> set[str]:
    return {x["path"] for x in json.loads((ROOT / "docs/OUTSIDE_PATHS.json").read_text())["paths"]}


def missing_paths(text: str, source: str) -> list[tuple[str, str]]:
    outside = outside_paths()
    tracked_files = tracked()
    missing = []
    for p in PATH_RE.findall(text):
        p = p.rstrip(".,)")
        p = re.sub(r":\d+(?:-\d+)?$", "", p)  # prose line references are not paths
        p = re.sub(r"::[A-Za-z_][A-Za-z0-9_]*$", "", p)  # Python symbol references are not paths
        if "/" not in p and not p.startswith(("CONTRACTS", "README", "AGENTS", "llms")):
            continue
        if p in tracked_files or (ROOT / p).exists() or p in outside:
            continue
        # Directory prefixes may be declared once.
        if any(p == o or p.startswith(o.rstrip("/") + "/") for o in outside):
            continue
        missing.append((source, p))
    return missing


def test_repo_paths_exist_or_are_declared_outside():
    missing = []
    for f in FILES:
        missing.extend(missing_paths((ROOT / f).read_text(), f))
    assert not missing, missing


def test_decision_entries_from_claim_ledger_wave_have_declared_paths():
    text = (ROOT / "docs/DECISIONS.md").read_text()
    # R38 is the first entry added by the claim-ledger/front-door wave. Earlier
    # entries are append-only history and are not rewritten to satisfy path hygiene.
    text = text[text.index("## R38."):]
    assert not missing_paths(text, "docs/DECISIONS.md")
