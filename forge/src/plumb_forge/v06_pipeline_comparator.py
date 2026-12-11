"""v0.6 sample comparator and train-constant glue split from the frozen pipeline script."""

from __future__ import annotations

import time
from pathlib import Path

from plumb_forge.v06_comparator import template_ocr_decimal_predict
from plumb_forge.v06_generate import generate_v06_tasks, tasks_digest
from plumb_forge.v06_render import render_packet
from plumb_forge.v06_score import score_one, select_train_constant, summarize_rows
from plumb_forge.v06_spec import TRAIN_QUADRUPLE

from .v06_pipeline_core import ROOT, base_artifact, sha_file, write_json
from .v06_pipeline_generate import load_frame, task_order_key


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
