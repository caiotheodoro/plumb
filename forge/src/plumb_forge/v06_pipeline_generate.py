"""v0.6 audit-frame generation glue split from the frozen pipeline script."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from plumb_forge.schema import Task
from plumb_forge.v06_generate import generate_v06_tasks
from plumb_forge.v06_spec import (
    AUDIT_QUADRUPLES,
    DIRECT_EVIDENCE_EXEMPTIONS,
    NUISANCE_TOLERANCES,
    STOP_RULES,
)

from .v06_pipeline_core import (
    base_artifact,
    read_jsonl,
    sha_text,
    write_json,
    write_jsonl,
)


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
