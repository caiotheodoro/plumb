from __future__ import annotations

import json
from pathlib import Path

from plumb_eval import status

ROOT = Path(__file__).resolve().parents[2]


def claims():
    return json.loads((ROOT / "docs" / "CLAIMS.json").read_text())["claims"]


def test_every_claim_has_artifact_or_reason():
    for c in claims():
        if c.get("artifact"):
            assert (ROOT / c["artifact"]).exists(), c["id"]
        else:
            assert c["status"] in {"NOT_VERIFIED", "RETRACTED"}, c["id"]
            assert c["resolution"], c["id"]


def test_not_verified_is_rendered():
    block = status.render()
    for c in claims():
        if c["status"] == "NOT_VERIFIED" and c["where"] == "README Status":
            assert any("NOT_VERIFIED" in line and ("7B" in line or c["id"] in line)
                       for line in block.splitlines()), c["id"]


def test_retracted_rows_are_labelled():
    text = (ROOT / "docs" / "BENCHMARK.md").read_text()
    assert "gpt-4o" in text and "RETRACTED" in text


def test_7b_flips_only_with_round3_check():
    c = next(c for c in claims() if c["id"] == "7b-extract")
    if c["status"] == "VERIFIED":
        assert (ROOT / "docs" / "artifacts" / "round3" / "MANIFEST.json").exists()


def test_red_team_is_generated_and_current():
    import subprocess
    import sys

    p = subprocess.run([sys.executable, str(ROOT / "eval/scripts/red_team.py"), "--check"],
                       cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
