"""v0.6 frozen-frame comparator glue split from the pipeline script."""

from __future__ import annotations

import time
from pathlib import Path

from plumb_forge.v06_comparator import (
    single_page_g702_decimal_predict,
    template_ocr_decimal_predict,
)
from plumb_forge.v06_score import score_one, summarize_rows

from .v06_pipeline_core import (
    ROOT,
    base_artifact,
    read_jsonl,
    sha_file,
    write_json,
    write_jsonl,
)
from .v06_pipeline_model import _load_tasks_by_id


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
