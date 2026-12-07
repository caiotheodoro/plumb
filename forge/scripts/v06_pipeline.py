#!/usr/bin/env python3
"""PLUMB-V06-SCAN harness.

Stages are explicit so the freeze/comparator/control machinery exists before
any benchmark model inference. All generated raw evidence is local-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))

from plumb_forge.schema import Task  # noqa: E402
from plumb_forge.v06_spec import (  # noqa: E402
    AUDIT_N_PER_SEED, AUDIT_QUADRUPLES, DECODING, DESIGN_QUADRUPLES,
    DIRECT_EVIDENCE_EXEMPTIONS, MODEL, MODEL_N_PER_SEED, MODEL_QUADRUPLES,
    NUISANCE_FIELDS, NUISANCE_TOLERANCES, PAPER_TOKEN_BUDGET, POWER_ASSUMPTIONS,
    PRE_REGISTERED_READINGS, PROMPT, PROTOCOL_VERSION, RESOURCE_CAPS, RUNTIME,
    SHUFFLE_PERMUTATIONS, SHUFFLE_SEED, STABILITY_REPEAT_N, TRAIN_QUADRUPLE,
)
from plumb_forge.v06_generate import generate_v06_tasks, tasks_digest  # noqa: E402
from plumb_forge.v06_validate import adversarial_cases, validate_oracle_frame  # noqa: E402
from plumb_forge.v06_leak import audit_leak  # noqa: E402
from plumb_forge.v06_comparator import single_page_g702_decimal_predict, template_ocr_decimal_predict  # noqa: E402
from plumb_forge.v06_render import render_packet  # noqa: E402
from plumb_forge.v06_score import (  # noqa: E402
    control_prediction, modal_constant_from_predictions, parse_completion,
    score_one, select_train_constant, summarize_rows, verdict_for)
from plumb_forge.v06_analysis import discordance, exact_power_mcnemar, hierarchical_bootstrap_diff, holm4, verdict_from_evidence  # noqa: E402
from plumb_forge.score import verdict_correct  # noqa: E402

ART = ROOT / "artifacts" / "v06"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_default(o):
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    if hasattr(o, "value"):
        return o.value
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    raise TypeError(f"not json serializable: {type(o)!r}")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=json_default) + "\n")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, default=json_default, separators=(",", ":")) + "\n")


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def working_tree_hash() -> str:
    """Hash tracked-file names and working-tree bytes, plus untracked source names.

    This is not a git tree object; it is an exact reproducibility fingerprint
    of the source state used to create the freeze artifact.
    """
    files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    h = hashlib.sha256()
    for name in sorted(files):
        p = ROOT / name
        if not p.is_file() or ".venv" in p.parts:
            continue
        h.update(name.encode() + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def base_artifact(schema: str) -> dict:
    return {
        "schema": schema,
        "protocol_version": PROTOCOL_VERSION,
        "benchmark_version": "0.6",
        "created_at_utc": utcnow(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_tree_sha256": working_tree_hash(),
        "deviations": [],
    }


def freeze(out: Path) -> dict:
    obj = base_artifact("plumb.v06_freeze/1")
    obj.update({
        "repo_commit": obj["code_commit"],
        "models": [MODEL],
        "runtime": {**RUNTIME, "binary_sha256": "recorded_after_build", "endpoint": RUNTIME["endpoint"]},
        "decoding": DECODING,
        "seeds": {
            "design": DESIGN_QUADRUPLES,
            "audit": AUDIT_QUADRUPLES,
            "model_eval": MODEL_QUADRUPLES,
            "train": TRAIN_QUADRUPLE,
            "shuffle": SHUFFLE_SEED,
            "bootstrap": 11,
            "seed_derivation": "audit streams SHA256-whitened from PLUMB-V06-SCAN audit i stream j; fixed before registered measurement",
        },
        "sample_plan": {"audit_n_per_seed": AUDIT_N_PER_SEED, "model_seeds": 10,
                        "model_n_per_seed": MODEL_N_PER_SEED,
                        "selection": 'sha256("plumb-v06:"+task_id) ascending within each seed'},
        "prompt_sha256": sha_text(PROMPT),
        "prompt": PROMPT,
        "stop_rules_sha256": sha_text(json.dumps(RESOURCE_CAPS, sort_keys=True)),
        "resource_caps": RESOURCE_CAPS,
        "paper_token_budget": PAPER_TOKEN_BUDGET,
        "power_assumptions": POWER_ASSUMPTIONS,
        "pre_registered_readings": PRE_REGISTERED_READINGS,
        "nuisance_fields": NUISANCE_FIELDS,
        "direct_evidence_exemptions": DIRECT_EVIDENCE_EXEMPTIONS,
        "nuisance_tolerances": NUISANCE_TOLERANCES,
        "mutation_ordering": "first five eligible forms in sha256('plumb-v06:'+task_id) order per seed and mutation type",
        "stability_repeat_n": STABILITY_REPEAT_N,
        "shuffle_permutations": SHUFFLE_PERMUTATIONS,
        "balancing_fallback": NUISANCE_TOLERANCES["fallback"],
        "oracle_contract": {
            "percent_tolerance": 0.0005,
            "percent_rounding_semantics": "printed three-decimal percent compared with cent-exact cumulative/contract; boundary equality is not an exception; no retainage rounding involved",
            "money_tolerance": 0.005,
            "retainage_rounding": "Decimal exact product of printed figures, ROUND_HALF_UP to cents",
            "schema_invalid": "non-finite, missing, negative-where-forbidden, or unit-inconsistent numeric fields",
        },
        "system": {"platform": platform.platform(), "python": sys.version,
                   "cpu": platform.processor(), "machine": platform.machine()},
    })
    write_json(out, obj)
    return obj


def task_order_key(task_id: str) -> str:
    return sha_text("plumb-v06:" + task_id)


def generate_one(args):
    quad, n, partition, legibility = args
    seed, pos, cue, layout = quad
    # Lower shared-VM priority in workers.
    try:
        os.nice(10)
    except Exception:
        pass
    cpu0 = time.process_time()
    tasks, metas, _ = generate_v06_tasks(seed, pos, cue, layout, n=n,
                                        partition=partition, legibility=legibility)
    return quad, [t.model_dump(mode="json") for t in tasks], metas, time.process_time() - cpu0


def write_seed_frame(outdir: Path, quad, task_dicts, metas) -> dict:
    seed = quad[0]
    write_jsonl(outdir / "tasks" / f"seed{seed}.jsonl", task_dicts)
    write_jsonl(outdir / "meta" / f"seed{seed}.jsonl", metas)
    ordered = sorted((x["task_id"] for x in task_dicts), key=task_order_key)
    combined = [m["combined_image_sha256"] for m in metas]
    manifest = base_artifact("plumb.task_manifest/1")
    manifest.update({
        "seed_quadruple": quad,
        "partition": task_dicts[0]["partition"] if task_dicts else "unknown",
        "n": len(task_dicts),
        "ordered_task_ids_sha256": sha_text("\n".join(ordered)),
        "ordered_task_ids": ordered,
        "task_digest_sha256": sha_text("\n".join(sorted(x["signature"] for x in task_dicts))),
        "image_digest_sha256": sha_text("\n".join(combined)),
        "oracle_label_digest": sha_text("\n".join(json.dumps(x["expected"], sort_keys=True) for x in task_dicts)),
        "nuisance_balancing_report": {
            "method": "injection-independent covariate randomization plus frozen inverse-probability audit fallback",
            "rejection_sampling": "oracle/legibility acceptance only; no post hoc nuisance selection",
            "tolerances": NUISANCE_TOLERANCES,
            "fallback_armed": True,
            "note": "Explicit balancing failure is reported by the audit rather than hidden.",
        },
        "direct_evidence_exemption_list": DIRECT_EVIDENCE_EXEMPTIONS,
        "exact_image_hash_collisions_in_seed": len(combined) - len(set(combined)),
    })
    write_json(outdir / "manifests" / f"seed{seed}.json", manifest)
    return manifest


def generate_audit(n: int, procs: int, legibility: bool, outdir: Path) -> None:
    jobs = [(q, n, "benchmark", legibility) for q in AUDIT_QUADRUPLES]
    started = time.time()
    if procs <= 1:
        results = [generate_one(j) for j in jobs]
    else:
        with mp.Pool(min(procs, 4)) as pool:
            results = pool.map(generate_one, jobs, chunksize=1)
    manifests = []
    cpu_total = 0.0
    for quad, tasks, metas, cpu in results:
        cpu_total += cpu
        manifests.append(write_seed_frame(outdir, quad, tasks, metas))
    write_json(outdir / "generation_ledger.json", {
        "schema": "plumb.generation_ledger/1", "created_at_utc": utcnow(),
        "n_per_seed": n, "seeds": len(jobs), "legibility_gate": legibility,
        "wall_seconds": time.time() - started,
        "cpu_seconds": cpu_total,
        "gpu_seconds": 0.0,
        "paid_api_usd": 0.0,
        "manifests": [m["seed_quadruple"] for m in manifests],
    })


def load_frame(outdir: Path, seeds: list[int] | None = None):
    tasks = []
    metas = []
    for path in sorted((outdir / "tasks").glob("seed*.jsonl")):
        seed = int(path.stem.replace("seed", ""))
        if seeds is not None and seed not in seeds:
            continue
        td = list(read_jsonl(path))
        md = list(read_jsonl(outdir / "meta" / path.name))
        tasks.extend(Task.model_validate(x) for x in td)
        metas.extend(md)
    return tasks, metas


def validate(outdir: Path, legibility_sample: int) -> dict:
    tasks, metas = load_frame(outdir)
    # Frozen mutation/task order is hash order within seed.
    by_seed = {}
    for t in tasks:
        by_seed.setdefault(t.seed, []).append(t)
    ordered = []
    for seed, rows in sorted(by_seed.items()):
        ordered.extend(sorted(rows, key=lambda t: task_order_key(t.task_id)))
    obj = validate_oracle_frame(ordered, mutation_per_seed=5,
                                legibility_sample=legibility_sample)
    obj.update(base_artifact("plumb.oracle_validation_v06/1"))
    obj["hand_written_adversarial_cases"] = adversarial_cases()
    obj["agreement_exact_clopper_pearson_note"] = "with zero disagreements the upper bound is 1-(0.025)^(1/N) one-sided 97.5%; compute from frame_size in artifact"
    write_json(outdir / "oracle_validation.json", obj)
    return obj


def leak(outdir: Path, exact: bool) -> dict:
    tasks, metas = load_frame(outdir)
    obj = audit_leak(tasks, metas, exact_signflips=exact)
    obj.update(base_artifact("plumb.leak_audit_v06/1"))
    write_json(outdir / "leak_audit.json", obj)
    return obj


def comparator(outdir: Path, n: int, seeds: list[int] | None) -> dict:
    tasks, metas = load_frame(outdir, seeds=seeds)
    by_seed = {}
    for t in tasks:
        by_seed.setdefault(t.seed, []).append(t)
    selected = []
    for seed, rows in sorted(by_seed.items()):
        selected.extend(sorted(rows, key=lambda t: task_order_key(t.task_id))[:max(1, n // max(1, len(by_seed)))])
    rows = []
    preds = []
    started = time.time()
    for t in selected:
        r = render_packet(t)
        pred, info = template_ocr_decimal_predict(r.pngs)
        preds.append(pred)
        row = score_one(t, pred)
        row.update({"task_id": t.task_id, "seed": t.seed, "arm": "template_ocr_decimal",
                    "parse_errors": info["parse_errors"],
                    "ocr_mean_char_score": info["ocr"]["mean_char_score"]})
        rows.append(row)
    summary = summarize_rows(rows)
    obj = base_artifact("plumb.controls_v06/1")
    obj.update({
        "arm": "template_ocr_decimal",
        "implemented": True,
        "source_sha256": sha_file(ROOT / "forge" / "src" / "plumb_forge" / "v06_comparator.py"),
        "renderer_source_sha256": sha_file(ROOT / "forge" / "src" / "plumb_forge" / "v06_render.py"),
        "n": len(rows),
        "selection": "first ceiling(n/seed-count) tasks in frozen hash order per selected seed",
        "summary": summary,
        "rows": rows,
        "wall_seconds": time.time() - started,
        "programmatic_ceiling": {"sw_recall_at_least": 0.99, "precision_at_least": 0.99,
                                  "meets": summary.get("severity_weighted_recall", 0) >= 0.99 and summary.get("precision", 0) >= 0.99},
    })
    write_json(outdir / "template_ocr_decimal.json", obj)
    return obj


def train_constant(outdir: Path, n: int) -> dict:
    q = TRAIN_QUADRUPLE
    tasks, metas, _ = generate_v06_tasks(*q, n=n, partition="train", legibility=False)
    sel = select_train_constant(tasks)
    obj = base_artifact("plumb.controls_v06/1")
    obj.update({"arm": "constant_train_best", "selection": sel,
                "train_file_digest": tasks_digest(tasks), "train_seed_quadruple": q,
                "selection_code_sha256": sha_file(ROOT / "forge" / "src" / "plumb_forge" / "v06_score.py")})
    write_json(outdir / "constant_train_best.json", obj)
    return obj


def dry_run(outdir: Path, n: int) -> dict:
    """Mock-scale validation of every non-model harness stage on design seeds."""
    outdir.mkdir(parents=True, exist_ok=True)
    results = {}
    for quad in DESIGN_QUADRUPLES:
        q, taskdicts, metas, cpu = generate_one((quad, n, "design", True))
        write_seed_frame(outdir, q, taskdicts, metas)
    results["oracle"] = validate(outdir, legibility_sample=0)
    results["leak_smoke"] = leak(outdir, exact=False)
    results["comparator"] = comparator(outdir, n=max(2, min(4, n)), seeds=None)
    results["train_constant_smoke"] = train_constant(outdir, n=max(10, n))
    return results



def prepare_model_frame(outdir: Path) -> dict:
    """Materialize the frozen 10x40 model frame and page images from the audit frame."""
    tasks, metas = load_frame(outdir)
    model_seeds = {q[0] for q in MODEL_QUADRUPLES}
    by_seed = {}
    for t in tasks:
        if t.seed in model_seeds:
            by_seed.setdefault(t.seed, []).append(t)
    frame_rows = []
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
                paths.append(str(path))
            frame_rows.append({"task_id": t.task_id, "seed": seed,
                               "image_paths": paths,
                               "image_sha256": packet.raw_sha256,
                               "combined_image_sha256": hashlib.sha256("".join(packet.raw_sha256).encode()).hexdigest(),
                               "selection_key": task_order_key(t.task_id)})
    # Seed-major frozen order; within seed the hash order above.
    frame_path = outdir / "model_frame.jsonl"
    write_jsonl(frame_path, frame_rows)
    obj = base_artifact("plumb.task_manifest/1")
    obj.update({"role": "model_frame", "n": len(frame_rows), "frame_jsonl": str(frame_path),
                "frame_sha256": sha_file(frame_path),
                "selection": "first 40 sha256('plumb-v06:'+task_id) per seed, seed-major order",
                "seeds": sorted(model_seeds)})
    write_json(outdir / "model_frame_manifest.json", obj)
    return obj


def _load_tasks_by_id(outdir: Path):
    tasks, _ = load_frame(outdir)
    return {t.task_id: t for t in tasks}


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
        # No structured numeric payload exists in the scan prompt, so both the
        # legacy regex arm and context-only arm are constant PASS unless prompt
        # contamination is present. That is their manipulation-check function.
        "context_only": control_prediction("always_pass"),
        "rule_program_text_v1": control_prediction("always_pass"),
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

    # Comparator on exactly the frame images. This is deterministic and cheap
    # relative to model inference; rows are score inputs, not hidden gold use.
    comp_rows = []
    comp_predictions = {}
    for fr in frame:
        t = tasks_by_id[fr["task_id"]]
        pngs = [Path(x).read_bytes() for x in fr["image_paths"]]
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

def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--out", type=Path, default=ART / "freeze.json")
    p = sub.add_parser("generate-audit")
    p.add_argument("--n", type=int, default=AUDIT_N_PER_SEED)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--no-legibility", action="store_true")
    p.add_argument("--outdir", type=Path, default=ART)
    p = sub.add_parser("validate")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--legibility-sample", type=int, default=0)
    p = sub.add_parser("leak")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--no-exact", action="store_true")
    p = sub.add_parser("comparator")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p = sub.add_parser("train-constant")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--n", type=int, default=1000)
    p = sub.add_parser("prepare-model")
    p.add_argument("--outdir", type=Path, default=ART)
    p = sub.add_parser("score-model")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--run-file", type=Path, required=True)
    p = sub.add_parser("dry-run")
    p.add_argument("--outdir", type=Path, default=ART / "dry-run")
    p.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    if args.cmd == "freeze":
        obj = freeze(args.out)
        print(json.dumps({"wrote": str(args.out), "schema": obj["schema"], "paper_feasible": obj["paper_token_budget"]["paper_feasible"]}, indent=2))
    elif args.cmd == "generate-audit":
        generate_audit(args.n, args.procs, not args.no_legibility, args.outdir)
        print(json.dumps({"wrote": str(args.outdir), "n_per_seed": args.n}))
    elif args.cmd == "validate":
        obj = validate(args.outdir, args.legibility_sample)
        print(json.dumps({"gate_pass": obj["gate_pass"], "disagreements": obj["disagreement_count"], "mutations": obj["mutation_summary"]}, indent=2))
    elif args.cmd == "leak":
        obj = leak(args.outdir, exact=not args.no_exact)
        print(json.dumps({"verdict": obj["verdict"], "wrote": str(args.outdir / "leak_audit.json")}, indent=2))
    elif args.cmd == "comparator":
        obj = comparator(args.outdir, args.n, args.seeds)
        print(json.dumps({"summary": obj["summary"], "ceiling": obj["programmatic_ceiling"]}, indent=2))
    elif args.cmd == "train-constant":
        obj = train_constant(args.outdir, args.n)
        print(json.dumps({"ids": obj["selection"]["ids"], "train_verdict_accuracy": obj["selection"]["train_verdict_accuracy"]}, indent=2))
    elif args.cmd == "prepare-model":
        obj = prepare_model_frame(args.outdir)
        print(json.dumps({"n": obj["n"], "frame_sha256": obj["frame_sha256"]}, indent=2))
    elif args.cmd == "score-model":
        obj = score_model(args.outdir, args.run_file)
        print(json.dumps({"verdict": obj["verdict"], "model_summary": obj["model_summary"]}, indent=2))
    elif args.cmd == "dry-run":
        dry_run(args.outdir, args.n)
        print(json.dumps({"dry_run": "complete", "outdir": str(args.outdir)}, indent=2))


if __name__ == "__main__":
    main()
