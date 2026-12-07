"""Committed v0.6 corrective evidence/status artifact checks."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "v06"


def test_corrective_terminal_surfaces_resource_and_programmatic_facts():
    verdict = json.loads((ART / "corrective_verdict.json").read_text())
    outcome = verdict["terminal_outcome"]
    assert outcome["model_lane_status"] == "RESOURCE_INFEASIBLE"
    assert outcome["benchmark_model_evidence_status"] == "ABSENT_RESOURCE_INFEASIBLE"
    assert outcome["instrument_finding"] == "PROGRAMMATICALLY_SOLVED"
    assert outcome["nuisance_boundedness_status"] == "NOT_ESTABLISHED"
    assert verdict["no_benchmark_model_inference_performed"] is True
    assert any("PROGRAMMATICALLY_SOLVED" in x for x in verdict["claims_allowed"])
    assert any("RESOURCE_INFEASIBLE" in x for x in verdict["claims_allowed"])


def test_corrective_controls_and_missing_endpoints_are_explicit():
    verdict = json.loads((ART / "corrective_verdict.json").read_text())
    for arm in ("context_only", "rule_program_text_v1", "oracle_gold"):
        assert verdict["control_statuses"][arm]["status"] == "EXECUTED"
        rows = (ART / f"score_rows_{arm}.jsonl").read_text().splitlines()
        assert len(rows) == 400
    assert verdict["control_statuses"]["constant_modal"]["status"] == "NOT_RUN_RESOURCE_INFEASIBLE"
    assert verdict["control_statuses"]["shuffled"]["status"] == "NOT_RUN_RESOURCE_INFEASIBLE"
    assert verdict["endpoint_statuses"]["stability_audit"].startswith("NOT_RUN_RESOURCE_INFEASIBLE")
    rule_rows = [json.loads(x) for x in (ART / "score_rows_rule_program_text_v1.jsonl").read_text().splitlines()]
    assert {r["control_execution_status"] for r in rule_rows} == {"EXECUTED_INPUT_NOT_PARSEABLE_EMPTY_PREDICTION"}
    assert all(r["control_execution_error"] for r in rule_rows)


def test_committed_evidence_manifest_and_verification_pass():
    manifest = json.loads((ART / "evidence" / "evidence_manifest.json").read_text())
    verification = json.loads((ART / "evidence" / "evidence_verification.json").read_text())
    archive = ART / "evidence" / "raw_audit_tasks_meta_v06.tar.xz"
    assert len(manifest["raw_task_meta_files"]) == 40
    assert len(manifest["model_frame_png_files"]) == 2000
    assert len(manifest["font_files"]) == 2
    assert archive.stat().st_size == manifest["archive"]["bytes"]
    assert verification["verification_pass"] is True
    assert verification["regenerated_pngs_checked"] == 2000
    assert verification["uses_model_inference"] is False
    assert verification["uses_untracked_production_artifacts"] is False


def test_leak_correction_downgrades_inverse_propensity_fallback():
    corr = json.loads((ART / "leak_boundedness_correction.json").read_text())
    assert corr["raw_unweighted_verdict_preserved"] == "NOT_BOUNDED"
    assert corr["balancing_failed_preserved"] == "BALANCING_FAILED"
    assert corr["nuisance_boundedness_status"] == "NOT_ESTABLISHED"
    assert "NOT_VALIDATION" in corr["inverse_propensity_table_status"]
