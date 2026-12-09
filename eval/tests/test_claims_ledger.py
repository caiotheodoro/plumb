from __future__ import annotations

import json
from pathlib import Path

import pytest

from plumb_eval import status
from plumb_eval.provenance import ProvenanceResolutionError, resolve_json_pointer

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


def test_every_claim_field_pointer_resolves_recursively():
    for c in claims():
        if not (c.get("artifact") and c.get("field")):
            continue
        artifact = json.loads((ROOT / c["artifact"]).read_text())
        resolve_json_pointer(artifact, c["field"])


def test_claim_pointer_resolver_negative_controls():
    artifact = {"rows": [{"field_accuracy": 1.0}], "escaped/key": {"~tilde": 2}, "": 3}
    assert resolve_json_pointer(artifact, "/rows/0/field_accuracy") == 1.0
    assert resolve_json_pointer(artifact, "/escaped~1key/~0tilde") == 2
    assert resolve_json_pointer(artifact, "/") == 3
    with pytest.raises(ProvenanceResolutionError):
        resolve_json_pointer(artifact, "/field_accuracy")
    with pytest.raises(ProvenanceResolutionError):
        resolve_json_pointer(artifact, "/rows/field_accuracy")
    with pytest.raises(ProvenanceResolutionError):
        resolve_json_pointer(artifact, "/rows/0/field_accuracy/nested")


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
