#!/usr/bin/env python3
"""Regenerate v0.6 public docs/cards from measurement artifacts only."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "v06"
DOCS = ROOT / "docs"


def load(name, default=None):
    p = ART / name
    return json.loads(p.read_text()) if p.exists() else default


def sha(path: Path) -> str | None:
    if not path.exists():
        return None
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    freeze = load("freeze.json", {})
    smoke = load("transport_smoke.json", {})
    gen = load("generation_ledger.json", {})
    oracle = load("oracle_validation.json", {})
    leak = load("leak_audit.json", {})
    comp = load("frame_comparator.json", {})
    original_verdict = load("verdict.json", {})
    corrective = load("corrective_verdict.json", {})
    verdict = corrective or original_verdict
    ledger = verdict.get("cost_compute_ledger", {})
    outcome = verdict.get("terminal_outcome", {})

    v = verdict.get("verdict", "INCOMPLETE")
    feasibility = freeze.get("token_context_feasibility", {})
    card = {
        "schema": "plumb.v06_measurement_card/1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": v,
        "terminal_outcome": outcome,
        "control_statuses": verdict.get("control_statuses", {}),
        "endpoint_statuses": verdict.get("endpoint_statuses", {}),
        "zero_information_model_lane": verdict.get("zero_information_model_lane", True),
        "no_benchmark_model_inference_performed": verdict.get("no_benchmark_model_inference_performed", True),
        "resource_feasibility": verdict.get("resource_feasibility", feasibility),
        "oracle": {
            "gate_pass": oracle.get("gate_pass"),
            "frame_size": oracle.get("frame_size"),
            "disagreement_count": oracle.get("disagreement_count"),
            "schema_invalid_count": oracle.get("schema_invalid_count"),
            "adversarial_cases_pass": oracle.get("adversarial_cases_pass"),
            "artifact_sha256": sha(ART / "oracle_validation.json"),
        },
        "leak": {
            "verdict": leak.get("unweighted_verdict") or leak.get("verdict"),
            "original_artifact_effective_verdict_downgraded": leak.get("verdict"),
            "unweighted_verdict": leak.get("unweighted_verdict"),
            "balancing_failed": leak.get("balancing_failed"),
            "nuisance_boundedness_status": outcome.get("nuisance_boundedness_status", "NOT_ESTABLISHED" if leak.get("unweighted_verdict") != "BOUNDED" else "BOUNDED"),
            "inverse_propensity_status": "POST_HOC_CIRCULAR_POST_TREATMENT_DESCRIPTIVE_DIAGNOSTIC_NOT_VALIDATION",
            "n_tasks": leak.get("n_tasks"),
            "artifact_sha256": sha(ART / "leak_audit.json"),
        },
        "frame_comparator": {
            "n": comp.get("n"),
            "template_ocr_decimal": comp.get("template_ocr_decimal"),
            "single_page_g702_decimal": comp.get("single_page_g702_decimal"),
            "programmatic_ceiling": comp.get("programmatic_ceiling"),
            "artifact_sha256": sha(ART / "frame_comparator.json"),
        },
        "generation": {
            "n_per_seed": gen.get("n_per_seed"), "seeds": gen.get("seeds"),
            "cpu_seconds": gen.get("cpu_seconds"), "wall_seconds": gen.get("wall_seconds"),
            "duplicate_integrity": gen.get("duplicate_integrity"),
            "artifact_sha256": sha(ART / "generation_ledger.json"),
        },
        "transport_smoke": {
            "observed_total_tokens_first_request": smoke.get("observed_total_tokens_first_request"),
            "context_fit_observed": smoke.get("context_fit_observed"),
            "projected_cpu_hours_400": smoke.get("projected_cpu_hours_400"),
            "projected_wall_hours_400": smoke.get("projected_wall_hours_400"),
            "max_memory_bytes_observed": smoke.get("max_memory_bytes_observed"),
            "cpu_projection_exceeds_cap": smoke.get("cpu_projection_exceeds_cap"),
            "artifact_sha256": sha(ART / "transport_smoke.json"),
        },
        "cost_compute_ledger": ledger,
        "claims_allowed": verdict.get("claims_allowed", []),
        "claims_forbidden": verdict.get("claims_forbidden", []),
        "evidence_preservation": {
            "manifest_sha256": sha(ART / "evidence" / "evidence_manifest.json"),
            "verification_sha256": sha(ART / "evidence" / "evidence_verification.json"),
            "archive_sha256": (load("evidence/evidence_manifest.json", {}).get("archive") or {}).get("sha256"),
        },
        "input_artifact_sha256": {
            "freeze": sha(ART / "freeze.json"),
            "verdict": sha(ART / "verdict.json"),
            "corrective_verdict": sha(ART / "corrective_verdict.json"),
        },
    }
    DOCS.mkdir(exist_ok=True)
    (DOCS / "V06_MEASUREMENT_CARD.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")

    comp_sum = comp.get("template_ocr_decimal") or {}
    single_sum = comp.get("single_page_g702_decimal") or {}
    rows = [
        "# v0.6 scan-multidoc measurement",
        "",
        "Generated by `forge/scripts/v06_report.py` from `artifacts/v06`; do not edit numbers by hand.",
        "",
        f"**Terminal model-lane status: `{outcome.get('model_lane_status', v)}`.** No benchmark model completion was requested. "
        f"**Independent instrument finding: `{outcome.get('instrument_finding', 'NOT_ESTABLISHED')}`.** "
        f"**Nuisance boundedness: `{outcome.get('nuisance_boundedness_status', 'NOT_ESTABLISHED')}`.**",
        "",
        "## Resource gate",
        "",
        "| quantity | value | source |",
        "|---|---:|---|",
        f"| observed total tokens, first train transport | {smoke.get('observed_total_tokens_first_request')} | `artifacts/v06/transport_smoke.json` |",
        f"| projected CPU-hours for 400 calls | {smoke.get('projected_cpu_hours_400')} | `artifacts/v06/transport_smoke.json` |",
        f"| projected wall-hours for 400 calls | {smoke.get('projected_wall_hours_400')} | `artifacts/v06/transport_smoke.json` |",
        f"| memory watermark bytes | {smoke.get('max_memory_bytes_observed')} | `artifacts/v06/transport_smoke.json` |",
        f"| CPU projection exceeds 30-hour cap | {smoke.get('cpu_projection_exceeds_cap')} | `artifacts/v06/transport_smoke.json` |",
        "",
        "The context fit, but projected CPU cost did not. The model lane therefore stopped before benchmark inference as `RESOURCE_INFEASIBLE`.",
        "",
        "## Instrument gates",
        "",
        "| gate | result | source |",
        "|---|---|---|",
        f"| oracle validation | `{oracle.get('gate_pass')}`; disagreements {oracle.get('disagreement_count')}; schema-invalid {oracle.get('schema_invalid_count')} | `artifacts/v06/oracle_validation.json` |",
        f"| leak audit raw unweighted | `{leak.get('unweighted_verdict')}`; boundedness `{outcome.get('nuisance_boundedness_status', 'NOT_ESTABLISHED')}`; inverse-propensity table is only a circular/post-treatment diagnostic | `artifacts/v06/leak_audit.json` |",
        f"| comparator n | {comp.get('n')} | `artifacts/v06/frame_comparator.json` |",
        f"| comparator severity-weighted recall | {comp_sum.get('severity_weighted_recall')} | `artifacts/v06/frame_comparator.json` |",
        f"| comparator precision | {comp_sum.get('precision')} | `artifacts/v06/frame_comparator.json` |",
        f"| comparator programmatic ceiling met | {(comp.get('programmatic_ceiling') or {}).get('meets')} | `artifacts/v06/frame_comparator.json` |",
        f"| single-page ablation severity-weighted recall | {single_sum.get('severity_weighted_recall')} | `artifacts/v06/frame_comparator.json` |",
        "",
        "## Controls, endpoints, and evidence preservation",
        "",
        "| surface | status |",
        "|---|---|",
        f"| context_only | `{((verdict.get('control_statuses') or {}).get('context_only') or {}).get('status')}` |",
        f"| rule_program_text_v1 | `{((verdict.get('control_statuses') or {}).get('rule_program_text_v1') or {}).get('status')}` |",
        f"| oracle_gold | `{((verdict.get('control_statuses') or {}).get('oracle_gold') or {}).get('status')}`; harness ceiling only |",
        f"| constant_modal | `{((verdict.get('control_statuses') or {}).get('constant_modal') or {}).get('status')}` |",
        f"| shuffled | `{((verdict.get('control_statuses') or {}).get('shuffled') or {}).get('status')}` |",
        f"| power/McNemar/Holm/bootstrap endpoints | `{(verdict.get('endpoint_statuses') or {}).get('power_recalculation')}` |",
        f"| stability audit | `{(verdict.get('endpoint_statuses') or {}).get('stability_audit')}` |",
        "",
        "Raw task/metadata rows are committed in the deterministic compressed evidence archive. Model-frame PNG bytes are deterministic renderer outputs and are verified by full regeneration with exact sha256 and byte-size equality; multi-GB public model weights remain external hash-pinned inputs and are not needed for this no-inference verification. Run `make v06-evidence-verify` in a fresh clone; it uses no network, no model inference, and no untracked production-worktree artifact. `make v06-evidence-extract` hash-checks and extracts the raw task/meta rows when a reproducer wants to rerun oracle/leak stages; after extraction, `make v06-prepare-model` deterministically materializes the frame images and `make v06-frame-comparator` recomputes the comparator rows.",
        "",
        "## Allowed and forbidden claims",
        "",
    ]
    rows.extend(f"- allowed: {x}" for x in card["claims_allowed"])
    rows.extend(f"- forbidden: {x}" for x in card["claims_forbidden"])
    rows.extend([
        "",
        "## Limitations",
        "",
        "- The result says nothing about real-world pay applications or frontier models.",
        "- The train-split smoke's CPU projection is an estimate from a steady-state `/proc` rate multiplied by a completed first-request wall time; it is not a metered 400-call run. The margin is large enough that the cap decision is not close.",
        "- Development and initial compile effort were not fully CPU-metered; unmetered categories are explicit in the verdict ledger rather than silently zeroed.",
        "- Correlated oracle contract misreading remains possible even when dual implementations and mutations agree. Oracle agreement is mechanical synthetic agreement, not practitioner or semantic validation.",
        "- The raw unweighted nuisance audit is NOT_BOUNDED and balancing failed. The inverse-propensity table is circular/post-treatment and is not boundedness evidence; nuisance boundedness is NOT_ESTABLISHED.",
        "- The quantitative legibility gate is guided replay of the generator's own templates/layout metadata. It is quantitative rendered-vs-source evidence, not human legibility validation and not a fully independent perception proxy.",
    ])
    (DOCS / "V06_SCAN.md").write_text("\n".join(rows) + "\n")

    readme = ROOT / "README.md"
    text = readme.read_text()
    block = "\n".join([
        "\n## v0.6 scan-multidoc lane (R28)",
        "",
        f"`artifacts/v06/freeze.json` froze PLUMB-V06-SCAN before benchmark inference. Benchmark model evidence is absent because the model lane is `{outcome.get('model_lane_status', v)}`: the pinned local runtime fit the 8192-token context but projected to about {smoke.get('projected_cpu_hours_400'):.2f} CPU-hours for 400 scan calls against a 30 CPU-hour cap, so no benchmark completion was requested. Independently, the exact frozen synthetic frame is `{outcome.get('instrument_finding', 'NOT_ESTABLISHED')}` under the mandatory blind template-OCR+Decimal comparator; nuisance boundedness is `{outcome.get('nuisance_boundedness_status', 'NOT_ESTABLISHED')}`. Instrument-gate details are generated in `docs/V06_SCAN.md` and `docs/V06_MEASUREMENT_CARD.json`. This is not evidence about real-world pay applications, frontier models, or Qwen2.5-VL capability.",
    ])
    new_text, count = re.subn(r"## v0\.6 scan-multidoc lane \(R28(?:, pre-measurement)?\)\n\n(?:.*?\n?)(?=\n## |\Z)", block + "\n", text, flags=re.S)
    if count == 0:
        new_text = text.rstrip() + "\n\n" + block + "\n"
    readme.write_text(new_text)
    print(json.dumps({"wrote": ["docs/V06_SCAN.md", "docs/V06_MEASUREMENT_CARD.json", "README.md"], "verdict": v}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
