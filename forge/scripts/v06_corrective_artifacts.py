#!/usr/bin/env python3
"""Write corrective provenance/boundedness artifacts without altering raw evidence."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
ART = ROOT / "artifacts" / "v06"

from plumb_forge.v06_spec import PROTOCOL_VERSION, STOP_RULES  # noqa: E402


def sha(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(name: str, obj: dict) -> None:
    (ART / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def base(schema: str) -> dict:
    return {
        "schema": schema,
        "protocol_version": PROTOCOL_VERSION,
        "benchmark_version": "0.6",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit_at_creation": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "deviations": ["R28C corrective artifact: supplements and references immutable first-pass artifacts; it does not rewrite frozen evidence or measurement bytes."],
    }


def main() -> int:
    leak = json.loads((ART / "leak_audit.json").read_text())
    balancing = json.loads((ART / "balancing_failed.json").read_text())
    stop_hash = hashlib.sha256(json.dumps(STOP_RULES, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    leak_corr = base("plumb.v06_leak_boundedness_correction/1")
    leak_corr.update({
        "original_leak_audit_sha256": sha(ART / "leak_audit.json"),
        "original_balancing_failed_sha256": sha(ART / "balancing_failed.json"),
        "raw_unweighted_verdict_preserved": leak.get("unweighted_verdict"),
        "balancing_failed_preserved": balancing.get("verdict"),
        "nuisance_boundedness_status": "NOT_ESTABLISHED",
        "inverse_propensity_table_status": "POST_HOC_CIRCULAR_POST_TREATMENT_DESCRIPTIVE_DIAGNOSTIC_NOT_VALIDATION",
        "diagnostic_not_validation_reasons": [
            "the same depth-3 discrimination tree supplies both propensity weights and the detector being reweighted",
            "multiple nuisance fields are post-injection/evidentiary consequences rather than pre-injection covariates",
            "categorical variables are ordinally encoded and the cents field is a high-cardinality concatenated code",
            "the fallback translation was corrected after the unweighted failure had been observed, so it is outcome-triggered post hoc evidence even though transparently recorded",
        ],
        "generation_time_balancing_control_status": "NOT_IMPLEMENTED_IN_FROZEN_FRAME",
        "why_not_retrospectively_repaired": "A noncircular generation-time control would require a newly frozen protocol and regenerated frame. Retroactive reweighting or regeneration cannot establish boundedness of the already measured frozen frame without replacing the evidence. No benchmark inference exists, so this correction is scientific-status clarification, not outcome repair.",
        "positive_model_skill_claim_permitted_from_frame": False,
    })
    write("leak_boundedness_correction.json", leak_corr)

    prov = base("plumb.v06_provenance_correction/1")
    prov.update({
        "artifact_policy": {
            "raw_structured_evidence": "20,000 task rows and 20,000 metadata rows are committed byte-for-byte in artifacts/v06/evidence/raw_audit_tasks_meta_v06.tar.xz with exact per-file sha256/bytes in evidence_manifest.json.",
            "rendered_model_frame_images": "2,000 PNGs are deterministic renderer outputs, not committed. evidence_verification.json records full regeneration and exact PNG-byte plus decoded-pixel verification. This avoids committing 100 MB of derivative images while retaining exact verification. The two exact DejaVu font files and license text are committed because rendering depends on their bytes; they are small and license-redistributable.",
            "large_external_inputs": "llama.cpp and public model weights are not committed. They are pinned by source commit/tag, exact file sha256 and byte counts in freeze.json; they are unnecessary for the no-inference evidence verification path.",
            "immutable_first_pass_bytes": "first-pass measurement/transport/comparator artifacts are not rewritten. Corrective artifacts supplement them and cite exact hashes.",
        },
        "original_artifact_sha256": {
            name: sha(ART / name) for name in [
                "freeze.json", "generation_ledger.json", "oracle_validation.json", "leak_audit.json",
                "balancing_failed.json", "model_frame_manifest.json", "model_frame.jsonl",
                "frame_comparator.json", "transport_smoke.json", "runtime_build.json", "verdict.json",
                "corrective_verdict.json",
            ]
        },
        "corrected_stop_rules": STOP_RULES,
        "corrected_stop_rules_sha256": stop_hash,
        "original_freeze_stop_hash_scope_defect": "freeze.json stop_rules_sha256 hashed only RESOURCE_CAPS, not the full retry/ordering/crash/no-edit/frame-stop rules. The frozen artifact is preserved; this field supplies the corrected hash by reference.",
        "generation_ledger_schema_correction": {
            "original_artifact": "artifacts/v06/generation_ledger.json",
            "missing_fields_in_original": ["code_commit", "code_tree_sha256", "protocol_version", "benchmark_version", "deviations", "full stop_rules_sha256"],
            "corrected_schema_implemented_for_future_generation": True,
            "original_bytes_rewritten": False,
        },
        "evidence_manifest_sha256": sha(ART / "evidence" / "evidence_manifest.json"),
        "evidence_verification_sha256": sha(ART / "evidence" / "evidence_verification.json"),
    })
    write("provenance_correction.json", prov)
    print(json.dumps({"wrote": ["leak_boundedness_correction.json", "provenance_correction.json"], "stop_rules_sha256": stop_hash}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
