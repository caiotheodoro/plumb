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


def test_repo_paths_exist_or_are_declared_outside():
    outside = {x["path"] for x in json.loads((ROOT / "docs/OUTSIDE_PATHS.json").read_text())["paths"]}
    tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())
    missing = []
    for f in FILES:
        for p in PATH_RE.findall((ROOT / f).read_text()):
            p = p.rstrip(".,)")
            p = re.sub(r":\d+(?:-\d+)?$", "", p)  # prose line references are not paths
            if "/" not in p and not p.startswith(("CONTRACTS", "README", "AGENTS", "llms")):
                continue
            if p in tracked or (ROOT / p).exists() or p in outside:
                continue
            # Directory prefixes may be declared once.
            if any(p == o or p.startswith(o.rstrip("/") + "/") for o in outside):
                continue
            missing.append((f, p))
    assert not missing, missing
