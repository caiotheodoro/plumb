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
from plumb_forge.v06_provenance import exact_source_provenance, sha_file, working_tree_hash  # noqa: E402

CORRECTIVE_OUTPUTS = [
    "artifacts/v06/corrective_verdict.json",
    "artifacts/v06/leak_boundedness_correction.json",
    "artifacts/v06/provenance_correction.json",
    "artifacts/v06/runtime_build_provenance_companion.json",
    "artifacts/v06/transport_smoke_provenance_companion.json",
]
CREATION_COMMAND = "cd forge && uv run --extra dev python ../forge/scripts/v06_corrective_artifacts.py"
VERDICT_COMMAND = (
    "cd forge && uv run --extra dev python ../forge/scripts/v06_pipeline.py terminal-verdict "
    "--resource-infeasible --output-name corrective_verdict.json"
)
REPRODUCTION_COMMANDS = [
    "cd forge && uv run --extra dev python ../forge/scripts/v06_evidence.py extract",
    VERDICT_COMMAND,
    CREATION_COMMAND,
]


def sha(path: Path) -> str | None:
    return sha_file(path) if path.exists() else None


def write(name: str, obj: dict) -> None:
    (ART / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def artifact_source_provenance() -> dict:
    return exact_source_provenance(
        creation_command=CREATION_COMMAND,
        reproduction_commands=REPRODUCTION_COMMANDS,
        regenerated_output_paths=CORRECTIVE_OUTPUTS,
        observed_working_tree_file_bytes_sha256=working_tree_hash(),
    )


def base(schema: str, source_provenance: dict) -> dict:
    return {
        "schema": schema,
        "protocol_version": PROTOCOL_VERSION,
        "benchmark_version": "0.6",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit_at_creation": source_provenance["commit"],
        "code_commit": source_provenance["commit"],
        "code_tree_sha256": source_provenance["git_tree_sha256"],
        "source_provenance": source_provenance,
        "deviations": [
            "R28C corrective artifact: supplements and references immutable first-pass artifacts; it does not rewrite frozen evidence or measurement bytes.",
            "R28C2 provenance correction: generated after the cited source commit; the output artifact is committed only in a successor artifact commit.",
        ],
    }


def git_bytes(rev_path: str) -> bytes:
    return subprocess.check_output(["git", "show", rev_path], cwd=ROOT)


def earliest_committed_byte_provenance(rel_path: str, current_sha256: str) -> dict:
    """Find the earliest ancestry commit whose bytes match the immutable artifact.

    This is archival provenance: it proves an exact commit/tree containing the
    preserved bytes. It is not retroactively asserted to be the pre-commit
    working tree in which the original program executed.
    """
    commits = subprocess.check_output(
        ["git", "log", "--format=%H", "--", rel_path], cwd=ROOT, text=True
    ).splitlines()
    matches = []
    for commit in reversed([x for x in commits if x]):
        try:
            data = git_bytes(f"{commit}:{rel_path}")
        except subprocess.CalledProcessError:
            continue
        if hashlib.sha256(data).hexdigest() == current_sha256:
            matches.append(commit)
    if not matches:
        raise RuntimeError(f"no ancestry commit contains current bytes for {rel_path}")
    commit = matches[0]
    tree = subprocess.check_output(["git", "rev-parse", f"{commit}^{{tree}}"], cwd=ROOT, text=True).strip()
    return {
        "code_commit": commit,
        "code_tree_sha256": tree,
        "semantics": "earliest commit/tree in current ancestry verified to contain the exact immutable artifact bytes; not asserted to be the original pre-commit execution working tree",
        "derivation": f"git log --format=%H -- {rel_path}; compare sha256(git show COMMIT:{rel_path}) with the current immutable artifact sha256",
    }


def provenance_companion(
    *,
    source_provenance: dict,
    original_name: str,
    missing_fields: list[str],
    deviation_id: str,
    original_note: str,
) -> dict:
    rel_path = f"artifacts/v06/{original_name}"
    path = ART / original_name
    original = json.loads(path.read_text())
    original_sha = sha_file(path)
    archival = earliest_committed_byte_provenance(rel_path, original_sha)
    freeze_deviations = []
    freeze_path = ART / "freeze.json"
    if freeze_path.exists():
        freeze_deviations = json.loads(freeze_path.read_text()).get("deviations", [])
    obj = base("plumb.v06_schema_deficient_provenance_companion/1", source_provenance)
    obj.update({
        "companion_for": rel_path,
        "immutable_companion": True,
        "companion_update_policy": "Never edit this companion in place. Any correction requires a new dated companion that cites this artifact's exact sha256.",
        "original_artifact": {
            "path": rel_path,
            "schema": original.get("schema"),
            "sha256": original_sha,
            "bytes": path.stat().st_size,
            "preservation": "ORIGINAL_BYTES_IMMUTABLE_NOT_REWRITTEN",
            "sha256_binding": "SHA-256 computed over the exact preserved file bytes",
            "verification_command": f"sha256sum {rel_path}",
        },
        "schema_deficiency": {
            "missing_common_fields_in_original": missing_fields,
            "original_note": original_note,
            "correction_method": "additive immutable companion only; no original measurement/transport byte was altered",
        },
        "supplied_common_provenance": {
            "protocol_version": PROTOCOL_VERSION,
            "benchmark_version": "0.6",
            **archival,
            "deviations": [
                f"{deviation_id}: the original artifact omitted required common provenance fields {missing_fields}; the omission is preserved and corrected only by this companion.",
                "The archival commit/tree proves where the exact bytes are preserved in git history. It is not claimed to reconstruct the uncommitted working tree used while the original program executed.",
            ],
            "inherited_freeze_deviations": freeze_deviations,
        },
    })
    return obj


def main() -> int:
    leak = json.loads((ART / "leak_audit.json").read_text())
    balancing = json.loads((ART / "balancing_failed.json").read_text())
    stop_hash = hashlib.sha256(json.dumps(STOP_RULES, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source_provenance = artifact_source_provenance()

    companion_specs = [
        (
            "runtime_build.json",
            "runtime_build_provenance_companion.json",
            ["code_commit", "code_tree_sha256", "protocol_version", "benchmark_version", "deviations"],
            "D-R28-PROVENANCE-RUNTIME-SCHEMA-01",
            "runtime_build.json is schema-deficient first-pass evidence for the pinned local runtime used in the resource stop",
        ),
        (
            "transport_smoke.json",
            "transport_smoke_provenance_companion.json",
            ["code_commit", "code_tree_sha256", "benchmark_version", "deviations"],
            "D-R28-PROVENANCE-TRANSPORT-SCHEMA-01",
            "transport_smoke.json is schema-deficient first-pass evidence for the resource infeasibility stop; protocol_version was present in the original",
        ),
    ]
    companion_names = []
    for original_name, companion_name, missing, deviation_id, note in companion_specs:
        companion = provenance_companion(
            source_provenance=source_provenance,
            original_name=original_name,
            missing_fields=missing,
            deviation_id=deviation_id,
            original_note=note,
        )
        write(companion_name, companion)
        companion_names.append(companion_name)

    leak_corr = base("plumb.v06_leak_boundedness_correction/1", source_provenance)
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

    prov = base("plumb.v06_provenance_correction/1", source_provenance)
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
                "corrective_verdict.json", "runtime_build_provenance_companion.json",
                "transport_smoke_provenance_companion.json",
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
        "schema_deficient_original_provenance_companions": {
            "artifacts/v06/runtime_build.json": {
                "companion": "artifacts/v06/runtime_build_provenance_companion.json",
                "companion_sha256": sha(ART / "runtime_build_provenance_companion.json"),
                "original_sha256": sha(ART / "runtime_build.json"),
                "original_bytes_rewritten": False,
            },
            "artifacts/v06/transport_smoke.json": {
                "companion": "artifacts/v06/transport_smoke_provenance_companion.json",
                "companion_sha256": sha(ART / "transport_smoke_provenance_companion.json"),
                "original_sha256": sha(ART / "transport_smoke.json"),
                "original_bytes_rewritten": False,
            },
        },
        "corrective_artifact_source_provenance_policy": "Corrective artifacts cite an exact post-commit git tree and explicitly separate regenerated output paths from source-input cleanliness. The archival companions do not claim to reconstruct unrecorded pre-commit execution trees.",
        "evidence_manifest_sha256": sha(ART / "evidence" / "evidence_manifest.json"),
        "evidence_verification_sha256": sha(ART / "evidence" / "evidence_verification.json"),
    })
    write("provenance_correction.json", prov)
    print(json.dumps({"wrote": [*companion_names, "leak_boundedness_correction.json", "provenance_correction.json"], "stop_rules_sha256": stop_hash}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
