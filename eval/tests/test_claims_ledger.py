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
        assert c.get("date"), c["id"]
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


def test_path_a_post_hoc_scope_is_rendered():
    block = status.render()
    assert any("Path A" in line and "post hoc" in line and "one training seed" in line
               for line in block.splitlines())


def test_round2_1000_scope_is_narrowed_in_handoff():
    text = (ROOT / "docs" / "HANDOFF.md").read_text()
    assert "field accuracy 1.000 — NARROWED: clean extract view only" in text
    assert "Field accuracy 1.000 on all 300 — NARROWED: clean" in text


def test_claim_resolution_does_not_imply_round3_check_exists_now():
    make = (ROOT / "Makefile").read_text()
    c = next(c for c in claims() if c["id"] == "7b-extract")
    assert "round3-check:" not in make
    assert "future make round3-check lane" in c["resolution"]
    assert "neither the rows nor that target exists at this commit" in c["resolution"]


def test_v06_claim_resolution_matches_present_reproduction_surface():
    make = (ROOT / "Makefile").read_text()
    c = next(c for c in claims() if c["id"] == "v06-terminal")
    assert "v06-evidence-verify" in make
    assert "inside make reproduce" in c["resolution"]
    assert "outside fresh-clone reproduce" not in c["resolution"]


def test_priced_stakes_claim_is_narrowed_and_traceable():
    c = next(c for c in claims() if c["id"] == "priced-stakes")
    assert c["status"] == "NARROWED"
    assert c["artifact"] == "docs/PRICED.json"
    assert "synthetic injection sizes" in c["resolution"]
    assert "without imputation" in c["resolution"]
    make = (ROOT / "Makefile").read_text()
    assert "priced-check" in make
    priced = json.loads((ROOT / "docs" / "PRICED.json").read_text())
    assert priced["inputs"]["minutes_to_clear_one_false_exception"]["status"] == "assumed"
    assert priced["not_priceable"]["path_a"]
    assert priced["not_priceable"]["7b_extract"]


def test_plan_status_does_not_call_prefreeze_harnesses_registered_evidence():
    text = (ROOT / "docs" / "PLAN-STATUS.md").read_text()
    assert "The H2H lane is prefreeze machinery only at this commit" in text
    assert "future registered H2H" in text
    assert "Prefreeze v0.7 harness machinery only; not frozen or run" in text
    assert "registered H2H is a substitute" not in text
    assert "Registered inside v0.7 preparation" not in text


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
