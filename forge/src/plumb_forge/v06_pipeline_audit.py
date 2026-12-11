"""v0.6 oracle-validation and leak-audit glue split from the frozen pipeline script."""

from __future__ import annotations

import time
from pathlib import Path

from plumb_forge.v06_leak import audit_leak
from plumb_forge.v06_validate import adversarial_cases, validate_oracle_frame

from .v06_pipeline_core import base_artifact, children_cpu_seconds, sha_file, write_json
from .v06_pipeline_generate import load_frame, task_order_key


def validate(outdir: Path, legibility_sample: int) -> dict:
    wall0 = time.time(); cpu0 = time.process_time(); child0 = children_cpu_seconds()
    tasks, metas = load_frame(outdir)
    # Frozen mutation/task order is hash order within seed.
    by_seed = {}
    for t in tasks:
        by_seed.setdefault(t.seed, []).append(t)
    ordered = []
    for seed, rows in sorted(by_seed.items()):
        ordered.extend(sorted(rows, key=lambda t: task_order_key(t.task_id)))
    prevalence = {}
    for seed, rows in sorted(by_seed.items()):
        counts = {}
        for t in rows:
            for e in t.expected.exceptions:
                counts[e.type.value] = counts.get(e.type.value, 0) + 1
        prevalence[str(seed)] = {
            "n": len(rows), "pass": sum(not t.expected.exceptions for t in rows),
            "flag": sum(bool(t.expected.exceptions) for t in rows),
            "class_counts": counts,
            "class_prevalence": {k: v / len(rows) for k, v in counts.items()},
            "flag_prevalence": sum(bool(t.expected.exceptions) for t in rows) / len(rows),
        }
    obj = validate_oracle_frame(ordered, mutation_per_seed=5,
                                legibility_sample=legibility_sample)
    obj["natural_prevalence_by_seed"] = prevalence
    obj.update(base_artifact("plumb.oracle_validation_v06/1"))
    obj["hand_written_adversarial_cases"] = adversarial_cases()
    obj["wall_seconds"] = time.time() - wall0
    obj["cpu_seconds"] = (time.process_time() - cpu0) + (children_cpu_seconds() - child0)
    obj["agreement_exact_clopper_pearson_note"] = "with zero disagreements the upper bound is 1-(0.025)^(1/N) one-sided 97.5%; compute from frame_size in artifact"
    write_json(outdir / "oracle_validation.json", obj)
    return obj


def leak(outdir: Path, exact: bool) -> dict:
    wall0 = time.time(); cpu0 = time.process_time(); child0 = children_cpu_seconds()
    tasks, metas = load_frame(outdir)
    obj = audit_leak(tasks, metas, exact_signflips=exact)
    obj["wall_seconds"] = time.time() - wall0
    obj["cpu_seconds"] = (time.process_time() - cpu0) + (children_cpu_seconds() - child0)
    obj.update(base_artifact("plumb.leak_audit_v06/1"))
    # Corrective semantics after adversarial verification: the originally frozen
    # inverse-propensity fallback uses the discrimination tree itself as the
    # propensity model and includes post-injection consequences. It is therefore
    # retained only as a descriptive sensitivity diagnostic. It cannot convert
    # an unweighted NOT_BOUNDED frame into validated boundedness.
    unweighted_verdict = obj["verdict"]
    reweighted = {}
    for cls, row in obj["classes"].items():
        reweighted[cls] = row["inverse_probability_reweighted_fallback"]["both_upper_pass"]
    reweighted_pass = bool(reweighted) and all(reweighted.values())
    obj["unweighted_verdict"] = unweighted_verdict
    obj["reweighted_boundedness_by_class"] = reweighted
    obj["reweighted_boundedness_pass"] = reweighted_pass
    obj["inverse_propensity_status"] = "POST_HOC_CIRCULAR_POST_TREATMENT_DESCRIPTIVE_DIAGNOSTIC_NOT_VALIDATION"
    obj["nuisance_boundedness_status"] = "BOUNDED" if unweighted_verdict == "BOUNDED" else "NOT_ESTABLISHED"
    obj["balancing_failed"] = unweighted_verdict != "BOUNDED"
    obj["verdict"] = unweighted_verdict
    write_json(outdir / "leak_audit.json", obj)
    if obj["balancing_failed"]:
        bf = base_artifact("plumb.balancing_failed_v06/1")
        bf.update({
            "verdict": "BALANCING_FAILED",
            "unweighted_leak_verdict": unweighted_verdict,
            "reweighted_boundedness_pass": reweighted_pass,
            "effective_leak_verdict": obj["verdict"],
            "nuisance_boundedness_status": obj["nuisance_boundedness_status"],
            "failing_unweighted_classes": [c for c, row in obj["classes"].items()
                                            if not (row["single_field"]["upper_pass"] and row["multi_field_depth3_tree"]["upper_pass"])],
            "interpretation": "The unweighted nuisance distribution failed the frozen bound. The inverse-propensity table is circular/post-treatment and is retained only as a descriptive diagnostic; nuisance boundedness is not established.",
            "leak_audit_sha256": sha_file(outdir / "leak_audit.json"),
        })
        write_json(outdir / "balancing_failed.json", bf)
    return obj
