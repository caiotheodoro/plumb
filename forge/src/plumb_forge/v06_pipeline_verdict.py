"""v0.6 effort ledger and terminal-verdict glue split from the pipeline script."""

from __future__ import annotations

import json
import time
from pathlib import Path

from plumb_forge.v06_analysis import verdict_from_evidence
from plumb_forge.v06_provenance import exact_source_provenance
from plumb_forge.v06_score import control_prediction, score_one, summarize_rows

from .v06_pipeline_core import (
    base_artifact,
    children_cpu_seconds,
    read_jsonl,
    sha_file,
    write_json,
    write_jsonl,
)
from .v06_pipeline_model import _load_tasks_by_id, execute_scan_deterministic_controls


def effort_ledger(outdir: Path) -> dict:
    """Artifact-derived effort ledger. Unknown effort is null, never invented."""
    entries = []
    def add(stage, path, wall_key="wall_seconds", cpu_key="cpu_seconds"):
        p = outdir / path
        if not p.exists():
            entries.append({"stage": stage, "status": "missing", "wall_seconds": None, "cpu_seconds": None})
            return
        try:
            x = json.loads(p.read_text())
            entries.append({"stage": stage, "status": "measured", "artifact": str(p),
                            "wall_seconds": x.get(wall_key), "cpu_seconds": x.get(cpu_key),
                            "gpu_seconds": x.get("gpu_seconds", 0.0), "paid_api_usd": x.get("paid_api_usd", 0.0)})
        except Exception as e:
            entries.append({"stage": stage, "status": "unreadable", "error": repr(e),
                            "wall_seconds": None, "cpu_seconds": None})
    add("audit_generation", "generation_ledger.json")
    add("oracle_validation", "oracle_validation.json")
    add("leak_audit", "leak_audit.json")
    add("train_constant", "constant_train_best.json")
    add("prepare_model_frame", "model_frame_manifest.json")
    add("frame_comparator", "frame_comparator.json")
    # Transport smoke uses a different exact/estimated structure.
    smokep = outdir / "transport_smoke.json"
    if smokep.exists():
        x = json.loads(smokep.read_text())
        row = (x.get("rows") or [{}])[0]
        entries.append({"stage": "train_transport_smoke", "status": "measured_wall_estimated_cpu",
                        "artifact": str(smokep), "wall_seconds": row.get("wall_seconds"),
                        "cpu_seconds": row.get("server_cpu_seconds_estimated"),
                        "gpu_seconds": 0.0, "paid_api_usd": 0.0})
    measured_cpu = sum(e["cpu_seconds"] or 0.0 for e in entries)
    measured_wall = sum(e["wall_seconds"] or 0.0 for e in entries)
    return {
        "schema": "plumb.effort_ledger/1",
        "entries": entries,
        "measured_cpu_seconds": measured_cpu,
        "measured_cpu_hours": measured_cpu / 3600.0,
        "measured_wall_seconds_summed": measured_wall,
        "gpu_seconds": 0.0,
        "paid_api_usd": 0.0,
        "human_labels": 0,
        "unmetered_or_incomplete": [
            "design/implementation/test wall and CPU effort before the measurement pipeline",
            "llama.cpp compile CPU effort (the first build was not wrapped in a CPU meter; provenance and hashes are exact)",
            "network download CPU effort (negligible but unmetered)",
        ],
        "note": "Null means unmetered. Summed wall is not elapsed time and parallel generation CPU is summed across workers.",
    }


def terminal_verdict(outdir: Path, resource_infeasible: bool = False, incomplete: bool = False,
                     output_name: str = "verdict.json") -> dict:
    """Write the terminal artifact when the ladder stops before benchmark inference.

    This is not a model result. It is the registered zero-information outcome
    required when an instrument gate terminates the lane.
    """
    frame_comp = json.loads((outdir / "frame_comparator.json").read_text())
    oracle = json.loads((outdir / "oracle_validation.json").read_text()) if (outdir / "oracle_validation.json").exists() else {}
    leak_obj = json.loads((outdir / "leak_audit.json").read_text()) if (outdir / "leak_audit.json").exists() else {}
    freeze_obj = json.loads((outdir / "freeze.json").read_text()) if (outdir / "freeze.json").exists() else {}
    feasibility = freeze_obj.get("token_context_feasibility") or {}
    if feasibility.get("within_cpu_cap") is False or feasibility.get("fits_context") is False:
        resource_infeasible = True
    evidence = {
        "resource_infeasible": resource_infeasible,
        "incomplete": incomplete,
        "oracle_gate_pass": oracle.get("gate_pass", False),
        "leak_verdict": leak_obj.get("verdict", "MISSING"),
        "leak_unweighted_verdict": leak_obj.get("unweighted_verdict"),
        "balancing_failed": leak_obj.get("balancing_failed"),
        "template_implemented": True,
        "template_solved": frame_comp["programmatic_ceiling"]["meets"],
        "track_leaks": False,
        "all_primary_reject": False,
        "quality_gates_pass": False,
    }
    # Frozen constant/floor controls on the exact frame. These are descriptive
    # instrument measurements because the model lane is resource-infeasible.
    tasks_by_id = _load_tasks_by_id(outdir)
    frame = list(read_jsonl(outdir / "model_frame.jsonl"))
    train_ids = []
    train_path = outdir / "constant_train_best.json"
    if train_path.exists():
        train_ids = json.loads(train_path.read_text())["selection"]["ids"]
    control_defs = {
        "always_pass": control_prediction("always_pass"),
        "flag_all": control_prediction("flag_all"),
        "flag_high": control_prediction("flag_high"),
        "constant_train_best": control_prediction("constant_train_best", train_constant=train_ids),
    }
    control_summaries = {}
    for name, pred in control_defs.items():
        rows = []
        for fr in frame:
            t = tasks_by_id[fr["task_id"]]
            row = score_one(t, pred)
            row.update({"task_id": t.task_id, "seed": t.seed, "arm": name})
            rows.append(row)
        control_summaries[name] = summarize_rows(rows)
        write_jsonl(outdir / f"score_rows_{name}.jsonl", rows)

    control_wall0 = time.time()
    control_cpu0 = time.process_time() + children_cpu_seconds()
    deterministic_control_details = execute_scan_deterministic_controls(outdir)
    deterministic_control_cost = {
        "cpu_seconds": (time.process_time() + children_cpu_seconds()) - control_cpu0,
        "wall_seconds": time.time() - control_wall0,
        "measurement_method": "time.process_time() plus resource.getrusage(RUSAGE_CHILDREN) delta around execute_scan_deterministic_controls; no child process is spawned by this control path",
        "measurement_scope": "execution, scoring, JSONL writing, and sha256 hashing of context_only, rule_program_text_v1, and oracle_gold on the frozen n=400 frame",
    }
    for arm, detail in deterministic_control_details.items():
        control_summaries[arm] = detail["summary"]

    # Descriptive prevalence-reweighted secondary metrics. Class recall is
    # computed from frozen type tuples; natural-prevalence weighting uses the
    # audit-frame prevalence for the task's seed. Equal-class recall is printed
    # beside it so the weighting direction is unambiguous.
    prevalence = {}
    val_path = outdir / "oracle_validation.json"
    if val_path.exists():
        prevalence = json.loads(val_path.read_text()).get("natural_prevalence_by_seed", {})
    def prevalence_metrics(rows):
        by_seed = {}
        for row in rows:
            by_seed.setdefault(str(row["seed"]), []).append(row)
        out = {}
        for sd, rr in sorted(by_seed.items()):
            prev = prevalence.get(sd, {}).get("class_prevalence", {})
            cls = sorted({x for r in rr for x in r["gold_types"]})
            rec = {}
            for c in cls:
                den = sum(c in r["gold_types"] for r in rr)
                rec[c] = (sum((c in r["gold_types"]) and (c in r["predicted_types"]) for r in rr) / den) if den else None
            weights = {c: prev.get(c, 0.0) for c in cls}
            wsum = sum(weights.values())
            out[sd] = {
                "class_recall": rec,
                "natural_prevalence_weights": weights,
                "prevalence_weighted_type_recall": (sum(weights[c] * (rec[c] or 0.0) for c in cls) / wsum) if wsum else None,
                "equal_class_type_recall": (sum(rec[c] or 0.0 for c in cls) / len(cls)) if cls else 1.0,
                "weighting_definition": "natural audit-frame class prevalence within seed; descriptive secondary metric only",
            }
        return out
    prevalence_weighted = {name: prevalence_metrics(list(read_jsonl(outdir / f"score_rows_{name}.jsonl")))
                           for name in control_defs}
    verdict = verdict_from_evidence(evidence)
    instrument_finding = ("PROGRAMMATICALLY_SOLVED" if frame_comp["programmatic_ceiling"]["meets"]
                          else "PROGRAMMATIC_CEILING_NOT_MET")
    nuisance_boundedness_status = ("BOUNDED" if leak_obj.get("unweighted_verdict") == "BOUNDED"
                                   else "NOT_ESTABLISHED")
    not_run_status = "NOT_RUN_RESOURCE_INFEASIBLE" if resource_infeasible else "NOT_RUN_NO_BENCHMARK_COMPLETIONS"
    evidence_verification = {}
    ev_path = outdir / "evidence" / "evidence_verification.json"
    if ev_path.exists():
        evidence_verification = json.loads(ev_path.read_text())
    corrective_evidence = dict(evidence)
    legacy_leak_verdict = corrective_evidence.pop("leak_verdict", None)
    if legacy_leak_verdict is not None:
        corrective_evidence["original_artifact_effective_verdict"] = {
            "value": legacy_leak_verdict,
            "status": "DOWNGRADED_NOT_VALIDATION",
            "source": "immutable first-pass evidence.leak_verdict copied from artifacts/v06/leak_audit.json/verdict.json",
            "interpretation": "original machine-readable label preserved by reference only; circular post-treatment inverse-propensity reweighting is not boundedness validation",
        }
    corrective_effort = {
        "deterministic_control_execution": {
            "status": "MEASURED_REGENERATED",
            **deterministic_control_cost,
            "prior_corrective_execution_cost": "IRRECOVERABLY_UNMETERED_NOT_ZERO; the first corrective run was not wrapped in a CPU meter and its cost cannot be reconstructed honestly. This object meters the exact regenerated execution instead of claiming the prior cost was zero.",
        },
        "evidence_verification": {
            "status": "MEASURED" if evidence_verification else "NOT_RUN",
            "cpu_seconds": evidence_verification.get("cpu_seconds"),
            "wall_seconds": evidence_verification.get("wall_seconds"),
            "regenerated_pngs_checked": evidence_verification.get("regenerated_pngs_checked"),
        },
        "corrective_implementation_documentation": "UNMETERED_NOT_ZERO",
        "benchmark_model_inference": "0 calls; no model evidence exists",
        "paid_api_usd": 0.0,
        "gpu_seconds": 0.0,
    }
    obj = base_artifact("plumb.v06_verdict/1")
    control_output_paths = [
        f"artifacts/v06/score_rows_{name}.jsonl"
        for name in (*control_defs, "context_only", "rule_program_text_v1", "oracle_gold")
    ]
    command_flags = []
    if resource_infeasible:
        command_flags.append("--resource-infeasible")
    if incomplete:
        command_flags.append("--incomplete")
    creation_command = (
        "cd forge && uv run --extra dev python ../forge/scripts/v06_pipeline.py terminal-verdict "
        + " ".join([*command_flags, "--output-name", output_name])
    )
    source_provenance = exact_source_provenance(
        creation_command=creation_command,
        reproduction_commands=[
            "cd forge && uv run --extra dev python ../forge/scripts/v06_evidence.py extract",
            creation_command,
        ],
        regenerated_output_paths=[f"artifacts/v06/{output_name}", *control_output_paths],
        observed_working_tree_file_bytes_sha256=obj["code_tree_sha256"],
    )
    obj["code_tree_sha256"] = source_provenance["git_tree_sha256"]
    obj["source_provenance"] = source_provenance
    obj.update({
        "verdict": verdict,
        "terminal_outcome": {
            "model_lane_status": "RESOURCE_INFEASIBLE" if resource_infeasible else verdict,
            "benchmark_model_evidence_status": "ABSENT_RESOURCE_INFEASIBLE" if resource_infeasible else "ABSENT_NO_COMPLETIONS",
            "instrument_finding": instrument_finding,
            "instrument_finding_scope": "exact frozen synthetic v0.6 scan packet frame only; no Qwen capability, practitioner, real-world, or general-OCR implication",
            "nuisance_boundedness_status": nuisance_boundedness_status,
            "nuisance_boundedness_note": (
                "Raw unweighted NOT_BOUNDED and BALANCING_FAILED are negative feasibility facts. "
                "The inverse-propensity table is a circular/post-treatment post hoc descriptive diagnostic, not boundedness validation."
                if nuisance_boundedness_status != "BOUNDED" else
                "Unweighted frozen boundedness gates passed."
            ),
        },
        "control_summaries": control_summaries,
        "deterministic_control_details": deterministic_control_details,
        "control_statuses": {
            **{name: {"status": "EXECUTED", "rows_path": f"artifacts/v06/score_rows_{name}.jsonl"} for name in control_defs},
            **{name: {"status": detail["status"], "rows_path": detail["rows_path"], "rows_sha256": detail["rows_sha256"]}
               for name, detail in deterministic_control_details.items()},
            "constant_modal": {"status": not_run_status, "reason": "requires benchmark model completions to materialize; none exist"},
            "shuffled": {"status": not_run_status, "reason": "requires benchmark model completions; none exist"},
            "template_ocr_decimal": {"status": "EXECUTED", "rows_path": "artifacts/v06/score_rows_template_ocr_decimal.jsonl"},
            "single_page_g702_decimal": {"status": "EXECUTED", "rows_path": "artifacts/v06/score_rows_single_page_g702_decimal.jsonl"},
        },
        "endpoint_statuses": {
            "verdict_accuracy_minus_constant_train_best": not_run_status,
            "verdict_accuracy_minus_flag_all": not_run_status,
            "sw_recall_minus_constant_train_best": not_run_status,
            "form_dependence_shuffled": not_run_status,
            "holm_multiplicity": not_run_status,
            "hierarchical_bootstrap": not_run_status,
            "power_recalculation": "NOT_RUN_RESOURCE_INFEASIBLE; frozen n=400 design-cell power remains a planning assumption, not an endpoint result",
            "stability_audit": "NOT_RUN_RESOURCE_INFEASIBLE; zero benchmark completions exist, so no stability evidence is fabricated",
            "oracle_gold": "EXECUTED_HARNESS_CEILING_ONLY",
        },
        "prevalence_reweighted_secondary_metrics": prevalence_weighted,
        "zero_information_model_lane": True,
        "no_benchmark_model_inference_performed": True,
        "evidence": corrective_evidence,
        "resource_feasibility": feasibility,
        "instrument_finding_if_resource_lane_not_run": instrument_finding,
        "frame_comparator": frame_comp,
        "artifact_sha256": {
            "freeze": sha_file(outdir / "freeze.json") if (outdir / "freeze.json").exists() else None,
            "generation_ledger": sha_file(outdir / "generation_ledger.json") if (outdir / "generation_ledger.json").exists() else None,
            "oracle_validation": sha_file(outdir / "oracle_validation.json") if (outdir / "oracle_validation.json").exists() else None,
            "leak_audit": sha_file(outdir / "leak_audit.json") if (outdir / "leak_audit.json").exists() else None,
            "model_frame": sha_file(outdir / "model_frame.jsonl") if (outdir / "model_frame.jsonl").exists() else None,
            "frame_comparator": sha_file(outdir / "frame_comparator.json") if (outdir / "frame_comparator.json").exists() else None,
        },
        "claims_allowed": [
            "Benchmark model evidence is absent: the model lane terminated as RESOURCE_INFEASIBLE before any benchmark completion.",
            (("On the exact frozen synthetic v0.6 scan packet frame, the mandatory blind image-only template-OCR+Decimal comparator meets the frozen programmatic ceiling; the instrument finding is PROGRAMMATICALLY_SOLVED for that bounded synthetic frame only.")
             if instrument_finding == "PROGRAMMATICALLY_SOLVED" else
             "The mandatory programmatic ceiling was not met on the exact frozen frame."),
        ],
        "claims_forbidden": [
            "Any claim about Qwen2.5-VL benchmark accuracy",
            "real-world pay-application accuracy",
            "frontier-model comparison",
            "proof no deterministic parser can solve any scan task",
            "any positive model-skill claim or claim that nuisance leakage was bounded on this frozen frame",
        ],
        "cost_compute_ledger": effort_ledger(outdir),
        "corrective_effort_accounting": corrective_effort,
        "negative_result_preservation": "The terminal negative/instrument result is reported without a decorative model row.",
    })
    write_json(outdir / output_name, obj)
    return obj
