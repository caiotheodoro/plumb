"""Committed v0.6 corrective evidence/status artifact checks."""

import hashlib
import json
import subprocess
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


def test_legacy_leak_verdict_copy_is_renamed_and_downgraded():
    verdict = json.loads((ART / "corrective_verdict.json").read_text())

    def keys(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                yield key
                yield from keys(value)
        elif isinstance(obj, list):
            for value in obj:
                yield from keys(value)

    assert "leak_verdict" not in set(keys(verdict))
    copied = verdict["evidence"]["original_artifact_effective_verdict"]
    assert copied["value"] == "BOUNDED_REWEIGHTED"
    assert copied["status"] == "DOWNGRADED_NOT_VALIDATION"
    assert "not boundedness validation" in copied["interpretation"]


def test_corrective_control_regeneration_is_metered_and_prior_cost_not_zeroed():
    verdict = json.loads((ART / "corrective_verdict.json").read_text())
    effort = verdict["corrective_effort_accounting"]["deterministic_control_execution"]
    assert effort["status"] == "MEASURED_REGENERATED"
    assert effort["cpu_seconds"] > 0
    assert effort["wall_seconds"] > 0
    assert "execute_scan_deterministic_controls" in effort["measurement_method"]
    assert effort["prior_corrective_execution_cost"].startswith("IRRECOVERABLY_UNMETERED_NOT_ZERO")


def test_schema_deficient_runtime_and_transport_have_exact_immutable_companions():
    cases = {
        "runtime_build.json": (
            "runtime_build_provenance_companion.json",
            "5738cf2d42594d4503b85cc7be3cd2333f5aca9a6777aee411ae1c466cda5e8a",
            ["code_commit", "code_tree_sha256", "protocol_version", "benchmark_version", "deviations"],
        ),
        "transport_smoke.json": (
            "transport_smoke_provenance_companion.json",
            "865851af8c9ad0b43df615548a33036e545acd6419f62d841dc8260b737ca0a7",
            ["code_commit", "code_tree_sha256", "benchmark_version", "deviations"],
        ),
    }
    for original_name, (companion_name, original_sha, missing) in cases.items():
        original_bytes = (ART / original_name).read_bytes()
        assert hashlib.sha256(original_bytes).hexdigest() == original_sha
        companion = json.loads((ART / companion_name).read_text())
        assert companion["immutable_companion"] is True
        assert companion["original_artifact"]["sha256"] == original_sha
        assert companion["original_artifact"]["bytes"] == len(original_bytes)
        assert companion["original_artifact"]["preservation"] == "ORIGINAL_BYTES_IMMUTABLE_NOT_REWRITTEN"
        assert companion["schema_deficiency"]["missing_common_fields_in_original"] == missing
        supplied = companion["supplied_common_provenance"]
        assert supplied["protocol_version"] == "v06-scan-r1"
        assert supplied["benchmark_version"] == "0.6"
        assert supplied["code_commit"] == "75f78601e12fa5a8d7bb44d04f18333946e690dd"
        assert supplied["code_tree_sha256"] == "0cc5dd8f654785d89050e6e8de84ba6f6f8a0ab1"
        assert supplied["deviations"]
        assert supplied["inherited_freeze_deviations"]


def test_corrective_artifacts_use_exact_post_commit_source_provenance():
    source_commit = "170a48bcc3f4c778fc052cfce9faa8adee246267"
    expected_tree = subprocess.check_output(
        ["git", "rev-parse", f"{source_commit}^{{tree}}"], cwd=ROOT, text=True
    ).strip()
    for name in (
        "corrective_verdict.json",
        "leak_boundedness_correction.json",
        "provenance_correction.json",
        "runtime_build_provenance_companion.json",
        "transport_smoke_provenance_companion.json",
    ):
        artifact = json.loads((ART / name).read_text())
        provenance = artifact["source_provenance"]
        assert artifact["code_commit"] == source_commit
        assert artifact["code_tree_sha256"] == expected_tree
        assert provenance["commit"] == source_commit
        assert provenance["git_tree_sha256"] == expected_tree
        assert provenance["post_commit_source_tree"] is True
        assert provenance["source_inputs_match_commit"] is True
        assert provenance["non_output_tracked_differences_at_creation"] == []
        assert provenance["reproduction_commands"]


def test_provenance_correction_references_companion_hashes_exactly():
    correction = json.loads((ART / "provenance_correction.json").read_text())
    companions = correction["schema_deficient_original_provenance_companions"]
    for original, entry in companions.items():
        companion_name = Path(entry["companion"]).name
        original_name = Path(original).name
        digest = hashlib.sha256((ART / companion_name).read_bytes()).hexdigest()
        original_digest = hashlib.sha256((ART / original_name).read_bytes()).hexdigest()
        assert entry["companion_sha256"] == digest
        assert entry["original_sha256"] == original_digest
        assert entry["original_bytes_rewritten"] is False
