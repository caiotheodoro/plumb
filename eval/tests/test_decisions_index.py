from __future__ import annotations

import re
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


def test_r_numbered_entries_are_numbered_unique_and_monotonic():
    headings = [x[3:] for x in (ROOT / "docs" / "DECISIONS.md").read_text().splitlines()
                if x.startswith("## ")
                and not x.startswith(("## Format", "## How to", "## YYYY-MM-DD — <study id>"))]
    first_r = next(i for i, h in enumerate(headings) if re.match(r"R\d+[A-Z]?\.\s", h))
    # Dated integration notes are governance records, not R-series study entries.
    # Any R-prefixed heading after the series starts must be well formed; silently
    # filtering malformed R-looking headings would hide numbering corruption.
    post_first = headings[first_r:]
    malformed = [h for h in post_first if h.startswith("R") and not re.match(r"R\d+[A-Z]?\.\s", h)]
    assert not malformed
    r_headings = [h for h in post_first if re.match(r"R\d+[A-Z]?\.\s", h)]
    assert r_headings

    base_numbers = [int(re.match(r"R(\d+)\.\s", h).group(1))
                    for h in r_headings if re.match(r"R\d+\.\s", h)]
    assert len(base_numbers) == len(set(base_numbers))
    assert base_numbers == sorted(base_numbers)
    assert base_numbers == list(range(base_numbers[0], base_numbers[-1] + 1))
