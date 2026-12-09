from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_index_lists_entry_headings_in_order():
    decisions = (ROOT / "docs" / "DECISIONS.md").read_text().splitlines()
    headings = [x[3:] for x in decisions if x.startswith("## ")
                and not x.startswith(("## Format", "## How to", "## YYYY-MM-DD — <study id>"))]
    idx = (ROOT / "docs/DECISIONS_INDEX.md").read_text()
    positions = [idx.index(h) for h in headings if h in idx]
    assert len(positions) == len(headings)
    assert positions == sorted(positions)


def test_decisions_index_check_exits_zero():
    p = subprocess.run([sys.executable, str(ROOT / "eval/scripts/decisions_index.py"), "--check"],
                       cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
