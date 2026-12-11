"""v0.6 model-frame preparation, deterministic controls, and scoring glue."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

from plumb_forge.score import verdict_correct
from plumb_forge.v06_analysis import (
    discordance,
    exact_power_mcnemar,
    hierarchical_bootstrap_diff,
    holm4,
    verdict_from_evidence,
)
from plumb_forge.v06_comparator import (
    single_page_g702_decimal_predict,
    template_ocr_decimal_predict,
)
from plumb_forge.v06_render import render_packet
from plumb_forge.v06_score import (
    control_prediction,
    modal_constant_from_predictions,
    parse_completion,
    scan_context_only_predict,
    score_one,
    summarize_rows,
    verdict_for,
)
from plumb_forge.v06_spec import MODEL_N_PER_SEED, MODEL_QUADRUPLES, PROMPT

from .v06_pipeline_core import (
    ROOT,
    base_artifact,
    read_jsonl,
    sha_file,
    write_json,
    write_jsonl,
)
from .v06_pipeline_generate import load_frame, task_order_key


def prepare_model_frame(outdir: Path) -> dict:
    """Materialize the frozen 10x40 model frame and page images from the audit frame."""
    wall0 = time.time(); cpu0 = time.process_time()
    tasks, metas = load_frame(outdir)
    model_seeds = {q[0] for q in MODEL_QUADRUPLES}
    by_seed = {}
    for t in tasks:
        if t.seed in model_seeds:
            by_seed.setdefault(t.seed, []).append(t)
    frame_rows = []
    meta_by_id = {t.task_id: m for t, m in zip(tasks, metas)}
    image_root = outdir / "model_images"
    for seed, rows in sorted(by_seed.items()):
        chosen = sorted(rows, key=lambda t: task_order_key(t.task_id))[:MODEL_N_PER_SEED]
        if len(chosen) < MODEL_N_PER_SEED:
            raise RuntimeError(f"seed {seed}: only {len(chosen)} tasks")
        for t in chosen:
            packet = render_packet(t)
            paths = []
            for k, png in enumerate(packet.pngs, 1):
                path = image_root / f"seed{seed}" / t.task_id / f"page{k}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists() or sha_file(path) != hashlib.sha256(png).hexdigest():
                    path.write_bytes(png)
                paths.append(str(path.relative_to(ROOT)))
            combined = hashlib.sha256("".join(packet.raw_sha256).encode()).hexdigest()
            original = meta_by_id[t.task_id]["combined_image_sha256"]
            if combined != original:
                raise RuntimeError(f"render nondeterminism for {t.task_id}: {combined} != {original}")
            frame_rows.append({"task_id": t.task_id, "seed": seed,
                               "image_paths": paths,
                               "image_sha256": packet.raw_sha256,
                               "combined_image_sha256": combined,
                               "generation_image_sha256": original,
                               "render_determinism_verified": True,
                               "selection_key": task_order_key(t.task_id)})
    # Seed-major frozen order; within seed the hash order above.
    frame_path = outdir / "model_frame.jsonl"
    write_jsonl(frame_path, frame_rows)
    obj = base_artifact("plumb.task_manifest/1")
    obj.update({"role": "model_frame", "n": len(frame_rows), "frame_jsonl": str(frame_path),
                "wall_seconds": time.time() - wall0, "cpu_seconds": time.process_time() - cpu0,
                "frame_sha256": sha_file(frame_path),
                "selection": "first 40 sha256('plumb-v06:'+task_id) per seed, seed-major order",
                "seeds": sorted(model_seeds)})
    write_json(outdir / "model_frame_manifest.json", obj)
    return obj


def _load_tasks_by_id(outdir: Path):
    tasks, _ = load_frame(outdir)
    return {t.task_id: t for t in tasks}


def _rule_program_text_v1_prediction(prompt: str):
    """Execute the historical regex+Decimal program without modifying it.

    The scan prompt is not a text-v1 payload. If the unmodified program cannot
    parse that input, the row is an explicit empty prediction plus an error
    string. The input is never repaired or supplemented with structured fields.
    """
    eval_path = str(ROOT / "eval")
    if eval_path not in sys.path:
        sys.path.insert(0, eval_path)
    try:
        from plumb_eval.rule_program import check_payload
        return check_payload(prompt), None
    except Exception as e:  # deliberately broad: records the exact failure class
        return verdict_for([]), f"{type(e).__name__}: {e}"


def execute_scan_deterministic_controls(outdir: Path) -> dict:
    """Execute cheap mandatory controls on the exact frozen 400-task frame.

    These rows are deterministic and require no model inference. They are kept
    separate from the original measurement artifacts so the first-pass raw
    comparator/transport bytes remain immutable.
    """
    frame = list(read_jsonl(outdir / "model_frame.jsonl"))
    tasks_by_id = _load_tasks_by_id(outdir)
    outputs = {}
    for arm in ("context_only", "rule_program_text_v1", "oracle_gold"):
        rows = []
        for fr in frame:
            task = tasks_by_id[fr["task_id"]]
            error = None
            if arm == "context_only":
                pred = scan_context_only_predict(task)
            elif arm == "rule_program_text_v1":
                pred, error = _rule_program_text_v1_prediction(PROMPT)
            else:
                pred = task.expected
            row = score_one(task, pred)
            row.update({"task_id": task.task_id, "seed": task.seed, "arm": arm})
            if error is not None:
                row["control_execution_error"] = error
                row["control_execution_status"] = "EXECUTED_INPUT_NOT_PARSEABLE_EMPTY_PREDICTION"
            else:
                row["control_execution_status"] = "EXECUTED"
            rows.append(row)
        write_jsonl(outdir / f"score_rows_{arm}.jsonl", rows)
        outputs[arm] = {
            "status": "EXECUTED",
            "summary": summarize_rows(rows),
            "rows_sha256": sha_file(outdir / f"score_rows_{arm}.jsonl"),
            "rows_path": f"artifacts/v06/score_rows_{arm}.jsonl",
        }
        if arm == "rule_program_text_v1":
            outputs[arm]["execution_note"] = (
                "The unmodified text-v1 parser was called on the scan prompt for every row. "
                "It could not parse scan instructions as a text-v1 payload; rows record the exact error and use an empty prediction. "
                "This is an executed manipulation control, not a hard-coded PASS."
            )
            outputs[arm]["distinct_execution_errors"] = sorted({r.get("control_execution_error", "") for r in rows})
        if arm == "context_only":
            outputs[arm]["execution_note"] = (
                "Structured metadata-only ablation: change-order applied/approved and current-due/waiver fields; no image pixels or gold labels."
            )
        if arm == "oracle_gold":
            outputs[arm]["execution_note"] = "Ceiling/harness row only; never a control floor."
    return outputs


def _permute_predictions_within_seed(predictions: dict, task_ids: list[str], seeds: list[int],
                                     permutations: int, seed: int):
    import random
    rng = random.Random(seed)
    by_seed = {}
    for tid, sd in zip(task_ids, seeds):
        by_seed.setdefault(sd, []).append(tid)
    for _ in range(permutations):
        perm = {}
        for sd, ids in by_seed.items():
            vals = [predictions[tid] for tid in ids]
            order = list(range(len(vals)))
            rng.shuffle(order)
            for tid, j in zip(ids, order):
                perm[tid] = vals[j]
        yield perm


def _sw_recall_rows(rows):
    total = sum(r["total"] for r in rows)
    return sum(r["caught"] for r in rows) / total if total else 1.0


def score_model(outdir: Path, run_file: Path) -> dict:
    """Score once from frozen run records; never repair completions or delete rows."""
    frame = list(read_jsonl(outdir / "model_frame.jsonl"))
    tasks_by_id = _load_tasks_by_id(outdir)
    run_rows = list(read_jsonl(run_file))
    by_task = {r["task_id"]: r for r in run_rows}
    model_predictions = {}
    model_rows = []
    for fr in frame:
        t = tasks_by_id[fr["task_id"]]
        rec = by_task.get(fr["task_id"])
        pred = parse_completion(rec["raw_completion"]) if rec else None
        model_predictions[fr["task_id"]] = pred
        row = score_one(t, pred)
        row.update({"task_id": t.task_id, "seed": t.seed, "arm": "qwen2.5-vl-3b-scan"})
        model_rows.append(row)

    # Constant/control rows on exactly the same frame.
    control_objs = {}
    train_obj = json.loads((outdir / "constant_train_best.json").read_text())
    train_ids = train_obj["selection"]["ids"]
    modal = modal_constant_from_predictions([model_predictions[f["task_id"]] for f in frame])
    controls = {
        "always_pass": control_prediction("always_pass"),
        "flag_all": control_prediction("flag_all"),
        "flag_high": control_prediction("flag_high"),
        "constant_train_best": control_prediction("constant_train_best", train_constant=train_ids),
        "constant_modal": control_prediction("constant_modal", modal_constant=modal["ids"]),
    }
    control_rows = {}
    for name, pred in controls.items():
        rows = []
        for fr in frame:
            t = tasks_by_id[fr["task_id"]]
            row = score_one(t, pred)
            row.update({"task_id": t.task_id, "seed": t.seed, "arm": name})
            rows.append(row)
        control_rows[name] = rows
        control_objs[name] = summarize_rows(rows)
    for name in ("context_only", "rule_program_text_v1"):
        rows = []
        for fr in frame:
            t = tasks_by_id[fr["task_id"]]
            if name == "context_only":
                pred = scan_context_only_predict(t)
                err = None
            else:
                pred, err = _rule_program_text_v1_prediction(PROMPT)
            row = score_one(t, pred)
            row.update({"task_id": t.task_id, "seed": t.seed, "arm": name})
            if err is not None:
                row["control_execution_error"] = err
                row["control_execution_status"] = "EXECUTED_INPUT_NOT_PARSEABLE_EMPTY_PREDICTION"
            rows.append(row)
        control_rows[name] = rows
        control_objs[name] = summarize_rows(rows)

    # Comparator on exactly the frame images. This is deterministic and cheap
    # relative to model inference; rows are score inputs, not hidden gold use.
    comp_rows = []
    comp_predictions = {}
    for fr in frame:
        t = tasks_by_id[fr["task_id"]]
        pngs = [(Path(x) if Path(x).is_absolute() else ROOT / x).read_bytes() for x in fr["image_paths"]]
        pred, info = template_ocr_decimal_predict(pngs)
        comp_predictions[fr["task_id"]] = pred
        row = score_one(t, pred)
        row.update({"task_id": t.task_id, "seed": t.seed, "arm": "template_ocr_decimal",
                    "parse_errors": info["parse_errors"]})
        comp_rows.append(row)
    control_rows["template_ocr_decimal"] = comp_rows
    control_objs["template_ocr_decimal"] = summarize_rows(comp_rows)

    # Reconciliation-manipulation ablation: deterministic extraction with only
    # the G702 page. If this reaches model accuracy, cross-document evidence is
    # not the difficulty driver; it is reported beside the primary controls.
    single_rows = []
    for fr in frame:
        t = tasks_by_id[fr["task_id"]]
        pred, info = single_page_g702_decimal_predict(Path(fr["image_paths"][0]).read_bytes())
        row = score_one(t, pred)
        row.update({"task_id": t.task_id, "seed": t.seed, "arm": "single_page_g702_decimal",
                    "parse_errors": info["parse_errors"]})
        single_rows.append(row)
    control_rows["single_page_g702_decimal"] = single_rows
    control_objs["single_page_g702_decimal"] = summarize_rows(single_rows)
    control_objs["oracle_gold"] = summarize_rows([score_one(tasks_by_id[f["task_id"]], tasks_by_id[f["task_id"]].expected) for f in frame])

    model_summary = summarize_rows(model_rows)
    model_correct = [int(verdict_correct(r)) for r in model_rows]
    endpoints = {}
    for comp in ("constant_train_best", "flag_all"):
        cc = [int(verdict_correct(r)) for r in control_rows[comp]]
        endpoints[f"verdict_accuracy_minus_{comp}"] = discordance(model_correct, cc)

    # Seed-level paired severity differences; exact seed sign-flip over 10 seeds.
    diffs = []
    seeds = sorted({r["seed"] for r in model_rows})
    for sd in seeds:
        mr = [r for r in model_rows if r["seed"] == sd]
        cr = [r for r in control_rows["constant_train_best"] if r["seed"] == sd]
        diffs.append(_sw_recall_rows(mr) - _sw_recall_rows(cr))
    obs = sum(diffs) / len(diffs)
    count = 0
    for bits in range(1 << len(diffs)):
        val = sum(((-1 if bits & (1 << i) else 1) * d for i, d in enumerate(diffs))) / len(diffs)
        if val >= obs - 1e-15:
            count += 1
    endpoints["sw_recall_minus_constant_train_best"] = {
        "seed_differences": diffs, "observed_mean_difference": obs,
        "exact_seed_signflip_p": count / (1 << len(diffs)),
        "assignments": 1 << len(diffs),
        "bootstrap": hierarchical_bootstrap_diff(model_rows, control_rows["constant_train_best"], resamples=10000, seed=11),
    }

    # Form-dependence: permute model predictions across forms within seed.
    ids = [f["task_id"] for f in frame]
    seed_list = [f["seed"] for f in frame]
    observed_sw = model_summary["severity_weighted_recall"]
    observed_va = model_summary["verdict_accuracy"]
    ge_sw = ge_va = 0
    perms = 10000
    for perm in _permute_predictions_within_seed(model_predictions, ids, seed_list, perms, 11):
        rows = []
        for fr in frame:
            t = tasks_by_id[fr["task_id"]]
            rows.append(score_one(t, perm[fr["task_id"]]))
        summ = summarize_rows(rows)
        ge_sw += int(summ["severity_weighted_recall"] >= observed_sw - 1e-15)
        ge_va += int(summ["verdict_accuracy"] >= observed_va - 1e-15)
    endpoints["form_dependence"] = {
        "sw_recall_p": (1 + ge_sw) / (1 + perms),
        "verdict_accuracy_p": (1 + ge_va) / (1 + perms),
        "permutations": perms, "observed_sw_recall": observed_sw,
        "observed_verdict_accuracy": observed_va,
    }
    pvals = {
        "verdict_vs_constant_train": endpoints["verdict_accuracy_minus_constant_train_best"]["p_one_sided"],
        "verdict_vs_flag_all": endpoints["verdict_accuracy_minus_flag_all"]["p_one_sided"],
        "sw_recall_vs_constant_train": endpoints["sw_recall_minus_constant_train_best"]["exact_seed_signflip_p"],
        "form_dependence": endpoints["form_dependence"]["sw_recall_p"],
    }
    holm = holm4(pvals)
    all_primary = all(v <= 0.025 for v in holm.values())
    comp_summary = control_objs["template_ocr_decimal"]
    template_solved = (comp_summary["severity_weighted_recall"] >= 0.99 and comp_summary["precision"] >= 0.99)
    quality = {
        "precision_not_worse_than_both_floors": model_summary["precision"] >= min(control_objs["constant_train_best"]["precision"], control_objs["flag_all"]["precision"]),
        "fp_not_worse_than_both_floors": model_summary["false_positives_per_task"] <= max(control_objs["constant_train_best"]["false_positives_per_task"], control_objs["flag_all"]["false_positives_per_task"]),
        "parse_rate": model_summary["parse_rate"],
        "output_concentration": model_summary["output_type_histogram"],
    }
    evidence = {
        "oracle_gate_pass": json.loads((outdir / "oracle_validation.json").read_text())["gate_pass"] if (outdir / "oracle_validation.json").exists() else False,
        "leak_verdict": json.loads((outdir / "leak_audit.json").read_text())["verdict"] if (outdir / "leak_audit.json").exists() else "MISSING",
        "template_implemented": True,
        "template_solved": template_solved,
        "track_leaks": False,
        "all_primary_reject": all_primary,
        "quality_gates_pass": quality["precision_not_worse_than_both_floors"] and quality["fp_not_worse_than_both_floors"],
    }
    verdict = verdict_from_evidence(evidence)
    obj = base_artifact("plumb.v06_verdict/1")
    obj.update({
        "model_summary": model_summary,
        "control_summaries": control_objs,
        "endpoints": endpoints,
        "holm_adjusted_p": holm,
        "power_recalculation": {
            "n": len(model_rows),
            "design_cell_power": exact_power_mcnemar(len(model_rows), 0.20, 0.10),
            "observed_discordance_constant_train": endpoints["verdict_accuracy_minus_constant_train_best"],
            "frame_enlargement_forbidden": True,
        },
        "modal_constant": modal,
        "train_constant": train_obj["selection"],
        "quality_gates": quality,
        "verdict": verdict,
        "claims_allowed": [],
        "claims_forbidden": ["real-world pay-application accuracy", "frontier-model comparison", "proof no deterministic parser can solve the task"],
        "negative_result_preservation": "All rows are printed regardless of sign; no seeds, parse failures or transport failures are deleted.",
    })
    # Row-level score artifact is large but sufficient for outside recompute.
    write_jsonl(outdir / "score_rows_model.jsonl", model_rows)
    for name, rows in control_rows.items():
        write_jsonl(outdir / f"score_rows_{name}.jsonl", rows)
    write_json(outdir / "verdict.json", obj)
    return obj
