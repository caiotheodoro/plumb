#!/usr/bin/env python3
"""PLUMB-V06-SCAN harness.

Stages are explicit so the freeze/comparator/control machinery exists before
any benchmark model inference. All generated raw evidence is local-only.
"""

from __future__ import annotations

import argparse
import resource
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
    SHUFFLE_PERMUTATIONS, SHUFFLE_SEED, STABILITY_REPEAT_N, STOP_RULES, TRAIN_QUADRUPLE,
    PAGE_WIDTH, PAGE_HEIGHT, PAGES_PER_TASK, FONT_PATH, FONT_BOLD_PATH, FONT_SIZE,
    CHAR_PITCH, LINE_PITCH, MAX_ROTATION_DEG, LEGIBILITY_MIN_CHAR_AGREEMENT,
)
from plumb_forge.v06_generate import generate_v06_tasks, tasks_digest  # noqa: E402
from plumb_forge.v06_validate import adversarial_cases, validate_oracle_frame  # noqa: E402
from plumb_forge.v06_leak import audit_leak  # noqa: E402
from plumb_forge.v06_comparator import single_page_g702_decimal_predict, template_ocr_decimal_predict  # noqa: E402
from plumb_forge.v06_render import render_packet  # noqa: E402
from plumb_forge.v06_score import (  # noqa: E402
    control_prediction, modal_constant_from_predictions, parse_completion,
    scan_context_only_predict, score_one, select_train_constant,
    stability_audit_rows, summarize_rows, verdict_for)
from plumb_forge.v06_analysis import discordance, exact_power_mcnemar, hierarchical_bootstrap_diff, holm4, verdict_from_evidence  # noqa: E402
from plumb_forge.v06_provenance import exact_source_provenance  # noqa: E402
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


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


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
        "stop_rules_sha256": sha_text(json.dumps(STOP_RULES, sort_keys=True, separators=(",", ":"))),
        "stop_rules": STOP_RULES,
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
            "schema_invalid": "non-finite, missing, unit-inconsistent, or negative-where-forbidden numeric fields; signed evidence is allowed for this_period, balance and current_due",
        },
        "rendering": {
            "page_width": PAGE_WIDTH, "page_height": PAGE_HEIGHT,
            "pages_per_task": PAGES_PER_TASK, "font_path": FONT_PATH,
            "font_bold_path": FONT_BOLD_PATH,
            "font_sha256": sha_file(Path(FONT_PATH)) if Path(FONT_PATH).exists() else None,
            "font_bold_sha256": sha_file(Path(FONT_BOLD_PATH)) if Path(FONT_BOLD_PATH).exists() else None,
            "font_size": FONT_SIZE, "char_pitch": CHAR_PITCH, "line_pitch": LINE_PITCH,
            "max_rotation_deg": MAX_ROTATION_DEG, "rotation_resample": "PIL nearest neighbour",
            "noise": "30-100 light-gray single-pixel speckles per page; no blur",
            "legibility_min_char_agreement": LEGIBILITY_MIN_CHAR_AGREEMENT,
            "legibility_decode_mode": "guided_layout_replay_generation_gate; comparator remains image-only/blind",
        },
        "system": {"platform": platform.platform(), "python": sys.version,
                   "cpu": platform.processor(), "machine": platform.machine()},
    })
    build_path = ART / "runtime_build.json"
    if build_path.exists():
        build = json.loads(build_path.read_text())
        obj["runtime"].update({
            "binary_sha256": build["binary_sha256"], "binary_path": build["binary_path"],
            "compiler": build["compiler"], "cmake": build["cmake"],
            "configure": build["configure"], "build": build["build"],
            "build_type": build["build_type"],
        })
        obj["runtime_build_artifact_sha256"] = sha_file(build_path)
    smoke_path = ART / "transport_smoke.json"
    if smoke_path.exists():
        smoke = json.loads(smoke_path.read_text())
        obj["transport_smoke"] = {
            "artifact_sha256": sha_file(smoke_path), "n": smoke["n"],
            "transport_ok": smoke["transport_ok"],
            "projected_cpu_hours_400": smoke["projected_cpu_hours_400"],
            "rows": smoke["rows"],
            "no_benchmark_outputs_read": smoke["no_benchmark_outputs_read"],
        }
        obj["token_context_feasibility"] = {
            "paper_feasible": obj["paper_token_budget"]["paper_feasible"],
            "smoke_transport_ok": smoke["transport_ok"],
            "max_prompt_tokens_observed": max((((r.get("usage") or {}).get("prompt_tokens") or r.get("server_log_total_tokens") or 0)) for r in smoke["rows"]),
            "max_total_tokens_observed": max((((r.get("usage") or {}).get("total_tokens") or r.get("server_log_total_tokens") or 0)) for r in smoke["rows"]),
            "context_tokens": DECODING["context_tokens"],
            "fits_context": all(((((r.get("usage") or {}).get("total_tokens") or r.get("server_log_total_tokens") or 0)) <= DECODING["context_tokens"]) for r in smoke["rows"]),
            "projected_cpu_hours_400": smoke["projected_cpu_hours_400"],
            "within_cpu_cap": smoke["projected_cpu_hours_400"] is not None and smoke["projected_cpu_hours_400"] <= RESOURCE_CAPS["cpu_hours"],
        }
    else:
        obj["transport_smoke"] = None
        obj["token_context_feasibility"] = {"status": "MISSING_BEFORE_THIS_FREEZE"}
    obj["deviations"] = [
        "D-R28-FREEZE-ORDER-01: an initial harness/freeze commit was made before the transport smoke because the local CMake dependency was missing; no benchmark inference or completed audit-frame artifact existed. The smoke/runtime/freeze ordering was corrected before registered measurement, and the deviation is preserved rather than erased.",
        "D-R28-ORACLE-SIGN-01: the first oracle-validation draft incorrectly schema-invalidated negative SOV balance, making OVERPAYMENT unreachable. Generation was stopped before any seed-frame artifact; both oracle implementations were corrected and the contract was re-frozen before restart.",
    ]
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
    all_images = []
    all_signatures = []
    structural_keys = []
    for _quad, tasks, metas, _cpu in results:
        all_images.extend(m["combined_image_sha256"] for m in metas)
        all_signatures.extend(t["signature"] for t in tasks)
        for t, m in zip(tasks, metas):
            structural_keys.append("|".join([
                str(m["line_count"]), str(m["change_order_count"]),
                str(round(m["application_size"], 0)), str(round(m["current_due"], 0)),
                ",".join(m["injected_types"])]))
    duplicate_integrity = {
        "exact_image_hash_collisions_across_seeds": len(all_images) - len(set(all_images)),
        "exact_normalized_signature_collisions_across_seeds": len(all_signatures) - len(set(all_signatures)),
        "structural_near_duplicate_definition": "coarse collision key: line count, CO count, whole-dollar application size/current due, injected type multiset; collisions are reported as a limitation, not proof of duplication",
        "structural_near_duplicate_key_collisions_across_seeds": len(structural_keys) - len(set(structural_keys)),
        "total_tasks": len(all_signatures),
    }
    ledger = base_artifact("plumb.generation_ledger/1")
    ledger.update({
        "n_per_seed": n, "seeds": len(jobs), "legibility_gate": legibility,
        "wall_seconds": time.time() - started,
        "cpu_seconds": cpu_total,
        "gpu_seconds": 0.0,
        "paid_api_usd": 0.0,
        "manifests": [m["seed_quadruple"] for m in manifests],
        "duplicate_integrity": duplicate_integrity,
        "stop_rules_sha256": sha_text(json.dumps(STOP_RULES, sort_keys=True, separators=(",", ":"))),
    })
    write_json(outdir / "generation_ledger.json", ledger)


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
    wall0 = time.time(); cpu0 = time.process_time()
    q = TRAIN_QUADRUPLE
    tasks, metas, _ = generate_v06_tasks(*q, n=n, partition="train", legibility=False)
    sel = select_train_constant(tasks)
    obj = base_artifact("plumb.controls_v06/1")
    obj.update({"arm": "constant_train_best", "selection": sel,
                "train_file_digest": tasks_digest(tasks), "train_seed_quadruple": q,
                "selection_code_sha256": sha_file(ROOT / "forge" / "src" / "plumb_forge" / "v06_score.py"),
                "wall_seconds": time.time() - wall0, "cpu_seconds": time.process_time() - cpu0})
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


def _frame_comparator_one(args):
    """Decode/score one frame row in a worker; process order is restored by map."""
    fr, task = args
    cpu0 = time.process_time()
    pngs = [(Path(x) if Path(x).is_absolute() else ROOT / x).read_bytes() for x in fr["image_paths"]]
    pred, info = template_ocr_decimal_predict(pngs)
    row = score_one(task, pred)
    row.update({"task_id": task.task_id, "seed": task.seed, "arm": "template_ocr_decimal",
                "parse_errors": info["parse_errors"],
                "ocr_mean_char_score": info["ocr"]["mean_char_score"]})
    pred1, info1 = single_page_g702_decimal_predict(pngs[0])
    row1 = score_one(task, pred1)
    row1.update({"task_id": task.task_id, "seed": task.seed, "arm": "single_page_g702_decimal",
                 "parse_errors": info1["parse_errors"]})
    return row, row1, time.process_time() - cpu0


def frame_comparator(outdir: Path) -> dict:
    """Run comparator and single-page ablation on exactly the frozen model frame.

    This stage is deliberately separate from model scoring: it is mandatory
    before benchmark inference, and a programmatic ceiling stops the model lane
    rather than decorating it with a zero-information model row.
    """
    frame = list(read_jsonl(outdir / "model_frame.jsonl"))
    tasks_by_id = _load_tasks_by_id(outdir)
    started_wall = time.time()
    import multiprocessing as mp
    payloads = [(fr, tasks_by_id[fr["task_id"]]) for fr in frame]
    with mp.Pool(min(4, max(1, len(payloads)))) as pool:
        results = pool.map(_frame_comparator_one, payloads, chunksize=1)
    comp_rows = [r[0] for r in results]
    single_rows = [r[1] for r in results]
    child_cpu = sum(r[2] for r in results)
    comp_summary = summarize_rows(comp_rows)
    single_summary = summarize_rows(single_rows)
    obj = base_artifact("plumb.controls_v06/1")
    obj.update({
        "role": "exact_model_frame_preinference_comparator",
        "sequencing": "run after model frame freeze and before any benchmark inference",
        "n": len(frame),
        "template_ocr_decimal": comp_summary,
        "single_page_g702_decimal": single_summary,
        "programmatic_ceiling": {
            "sw_recall_at_least": 0.99, "precision_at_least": 0.99,
            "meets": comp_summary["severity_weighted_recall"] >= 0.99 and comp_summary["precision"] >= 0.99,
        },
        "cpu_seconds": child_cpu,
        "wall_seconds": time.time() - started_wall,
        "source_sha256": sha_file(ROOT / "forge" / "src" / "plumb_forge" / "v06_comparator.py"),
    })
    write_jsonl(outdir / "score_rows_template_ocr_decimal.jsonl", comp_rows)
    write_jsonl(outdir / "score_rows_single_page_g702_decimal.jsonl", single_rows)
    write_json(outdir / "frame_comparator.json", obj)
    return obj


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
    p = sub.add_parser("frame-comparator")
    p.add_argument("--outdir", type=Path, default=ART)
    p = sub.add_parser("terminal-verdict")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--resource-infeasible", action="store_true")
    p.add_argument("--incomplete", action="store_true")
    p.add_argument("--output-name", default="verdict.json")
    p = sub.add_parser("stability")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--primary-run", type=Path, required=True)
    p.add_argument("--repeat-run", type=Path, required=True)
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
    elif args.cmd == "frame-comparator":
        obj = frame_comparator(args.outdir)
        print(json.dumps({"ceiling": obj["programmatic_ceiling"], "template": obj["template_ocr_decimal"]}, indent=2))
    elif args.cmd == "terminal-verdict":
        obj = terminal_verdict(args.outdir, args.resource_infeasible, args.incomplete, args.output_name)
        print(json.dumps({"verdict": obj["verdict"], "terminal_outcome": obj["terminal_outcome"], "output": args.output_name}, indent=2))
    elif args.cmd == "stability":
        obj = stability_audit_rows(list(read_jsonl(args.primary_run)), list(read_jsonl(args.repeat_run)), 40)
        obj.update(base_artifact("plumb.v06_stability/1"))
        write_json(args.outdir / "stability_audit.json", obj)
        print(json.dumps({"answered_pairs": obj["answered_pairs"], "raw_disagreements": obj["raw_disagreements"], "underpowered": obj["underpowered"]}, indent=2))
    elif args.cmd == "score-model":
        obj = score_model(args.outdir, args.run_file)
        print(json.dumps({"verdict": obj["verdict"], "model_summary": obj["model_summary"]}, indent=2))
    elif args.cmd == "dry-run":
        dry_run(args.outdir, args.n)
        print(json.dumps({"dry_run": "complete", "outdir": str(args.outdir)}, indent=2))


if __name__ == "__main__":
    main()
