"""Shortcut gap: a predictor's score on benchmark v0.2 minus its score on the
position twin v0.3, paired by task id.

v0.2 puts every line-level injection on the first or last schedule line. v0.3
is the same 1000 tasks with those injections on lines drawn from a separate
position seed (`plumb_forge.generate.benchmark_tasks`). A predictor that
checks every line scores the same on both; one that reads positions loses
score on v0.3. The gap is that loss.

A gap of zero is only informative for a predictor that catches line-level
exceptions at all, so every gap is printed beside per-type recall for
MATH_ERROR, OVERPAYMENT and PERCENT_OVERSTATED on both files.

Protocol: docs/DECISIONS.md, 2026-12-02 (R8). Percentile bootstrap over
tasks, 10,000 resamples, numpy seed 11.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from plumb_forge.schema import ExceptionType, Task, Verdict
from plumb_forge.score import class_recall, score_predictions, summarize
from plumb_forge.verify import verify
from plumb_forge.version import (
    BENCHMARK_VERSION,
    POSITION_TWIN_VERSION,
    tasks_version,
)

from . import floors as F

ROOT = Path(__file__).resolve().parents[2]
RESAMPLES = 10_000
BOOT_SEED = 11
LINE_TYPES = (ExceptionType.MATH_ERROR, ExceptionType.OVERPAYMENT,
              ExceptionType.PERCENT_OVERSTATED)
POSITIVE_CONTROLS = ("oracle_first_last", "cues_position_fixed")
NEGATIVE_CONTROLS = ("oracle", "flag_all", "context_only", "cues_position_blind")


def _cache_path(version: str, data_dir: Path) -> Path:
    return data_dir / f"benchmark.v{version}.jsonl"


def benchmark_pair(data_dir: Path | None = None, seed: int = 777, n: int = 1000,
                   position_seed: int = F.POSITION_SEED,
                   expect: dict | None = None) -> tuple[list[Task], list[Task]]:
    """(v0.2 tasks, v0.3 tasks). Generated, or read from `data_dir` when a
    cached file is there. A cached file is never trusted: its content
    signature digest is recomputed from the fields and must equal `expect`
    (the committed docs/FLOORS.json digests), and its stored gold must equal
    a fresh oracle verdict on every task."""
    from plumb_forge.contamination import signature_of
    import hashlib
    out = []
    for version, pos in ((BENCHMARK_VERSION, None),
                         (POSITION_TWIN_VERSION, position_seed)):
        path = None if data_dir is None else _cache_path(version, Path(data_dir))
        if path is not None and path.exists():
            tasks = [Task.model_validate_json(ln)
                     for ln in path.read_text().splitlines() if ln.strip()]
        else:
            tasks = F.generate_benchmark(seed, n, pos)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
        if tasks_version(tasks, str(path)) != version or len(tasks) != n:
            raise ValueError(f"{path}: not {n} tasks of benchmark v{version}")
        if any(t.expected != verify(t.payapp, t.context) for t in tasks):
            raise ValueError(f"{path}: stored gold differs from the oracle")
        if expect is not None:
            digest = hashlib.sha256(
                "".join(signature_of(t) for t in tasks).encode()).hexdigest()
            if digest != expect[version]:
                raise ValueError(
                    f"benchmark v{version}: signature digest {digest} is not "
                    f"the committed docs/FLOORS.json value {expect[version]}")
        out.append(tasks)
    a, b = out
    if [t.task_id for t in a] != [t.task_id for t in b]:
        raise ValueError("v0.2 and v0.3 task ids differ; the gap is not paired")
    return a, b


def committed_digests() -> dict:
    fl = json.loads((ROOT / "docs" / "FLOORS.json").read_text())
    twin = fl["v" + POSITION_TWIN_VERSION]
    return {BENCHMARK_VERSION: fl["benchmark"]["signature_digest_sha256"],
            POSITION_TWIN_VERSION: twin["benchmark"]["signature_digest_sha256"]}


def score_rows(tasks: list[Task], predict: Callable[[Task], Verdict | None]):
    preds = [predict(t) for t in tasks]
    return [score_predictions(t.expected, p) for t, p in zip(tasks, preds)], preds


def row_arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-task (caught weight, total weight, verdict correct)."""
    c = np.array([r["caught"] for r in rows], float)
    t = np.array([r["total"] for r in rows], float)
    v = np.array([float(bool(r["parsed"]) and (r["emitted"] > 0) == (r["total"] > 0))
                  for r in rows], float)
    return c, t, v


def _ci(x: np.ndarray) -> list[float]:
    return [round(float(np.percentile(x, 2.5)), 4),
            round(float(np.percentile(x, 97.5)), 4)]


def paired_gap(rows_a: list[dict], rows_b: list[dict],
               resamples: int = RESAMPLES, seed: int = BOOT_SEED) -> dict:
    """Metric on `rows_a` minus metric on `rows_b`, same task order."""
    ca, ta, va = row_arrays(rows_a)
    cb, tb, vb = row_arrays(rows_b)
    n = len(ca)
    assert n == len(cb)
    rng = np.random.default_rng(seed)
    sw = np.empty(resamples)
    vd = np.empty(resamples)
    for lo in range(0, resamples, 500):
        idx = rng.integers(0, n, (min(500, resamples - lo), n))
        sw[lo:lo + len(idx)] = (ca[idx].sum(1) / ta[idx].sum(1)
                                - cb[idx].sum(1) / tb[idx].sum(1))
        vd[lo:lo + len(idx)] = va[idx].mean(1) - vb[idx].mean(1)
    sw_point = float(ca.sum() / ta.sum() - cb.sum() / tb.sum())
    v_point = float(va.mean() - vb.mean())
    return {
        "severity_weighted_recall": {
            "v" + BENCHMARK_VERSION: round(float(ca.sum() / ta.sum()), 4),
            "v" + POSITION_TWIN_VERSION: round(float(cb.sum() / tb.sum()), 4),
            "gap": round(sw_point, 4), "ci95": _ci(sw),
            "exactly_zero": bool(np.array_equal(ca, cb) and np.array_equal(ta, tb)),
        },
        "verdict_accuracy": {
            "v" + BENCHMARK_VERSION: round(float(va.mean()), 4),
            "v" + POSITION_TWIN_VERSION: round(float(vb.mean()), 4),
            "gap": round(v_point, 4), "ci95": _ci(vd),
            "exactly_zero": bool(np.array_equal(va, vb)),
        },
        "tasks_with_a_different_score_row": int(sum(
            1 for x, y in zip(rows_a, rows_b) if x != y)),
    }


def line_type_recall(tasks: list[Task], preds: list[Verdict | None]) -> dict:
    gold = [t.expected for t in tasks]
    return {ty.value: round(class_recall(gold, preds, ty), 4) for ty in LINE_TYPES}


def excludes_zero(ci: list[float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


def build_report(a: list[Task], b: list[Task], floor_seed: int = 0,
                 legacy_vacuous_precision: bool = False) -> dict:
    """Gap for every model-free predictor, with the control verdict."""
    rows: dict[str, dict] = {}
    pa, pb = F.predictors(floor_seed), F.predictors(floor_seed)
    for name in pa:
        ra, preds_a = score_rows(a, pa[name])
        rb, preds_b = score_rows(b, pb[name])
        g = paired_gap(ra, rb)
        g["role"] = ("positive_control" if name in POSITIVE_CONTROLS else
                     "negative_control" if name in NEGATIVE_CONTROLS else "floor")
        prec_a = summarize(
            ra, legacy_vacuous_precision=legacy_vacuous_precision)["precision"]
        prec_b = summarize(
            rb, legacy_vacuous_precision=legacy_vacuous_precision)["precision"]
        g["precision"] = {
            "v" + BENCHMARK_VERSION: None if prec_a is None else round(prec_a, 4),
            "v" + POSITION_TWIN_VERSION: None if prec_b is None else round(prec_b, 4)}
        g["line_type_recall"] = {"v" + BENCHMARK_VERSION: line_type_recall(a, preds_a),
                                 "v" + POSITION_TWIN_VERSION: line_type_recall(b, preds_b)}
        rows[name] = g
    neg_ok = all(rows[k][m]["exactly_zero"] for k in NEGATIVE_CONTROLS
                 for m in ("severity_weighted_recall", "verdict_accuracy"))
    pos_ok = all(excludes_zero(rows[k]["severity_weighted_recall"]["ci95"])
                 and rows[k]["severity_weighted_recall"]["gap"] > 0
                 for k in POSITIVE_CONTROLS)
    return {
        "what": "Shortcut gap: score on benchmark v0.2 minus score on its "
                "position twin v0.3, per model-free predictor, paired by task "
                "id. Regenerate with `make gap`. Protocol: docs/DECISIONS.md "
                "2026-12-02 (R8).",
        "benchmark_versions": [BENCHMARK_VERSION, POSITION_TWIN_VERSION],
        "n": len(a),
        "signature_digest_sha256": {
            BENCHMARK_VERSION: F.signature_digest(a),
            POSITION_TWIN_VERSION: F.signature_digest(b)},
        "pairing": F.pairing_audit(a, b),
        "bootstrap": {"unit": "task", "resamples": RESAMPLES, "seed": BOOT_SEED,
                      "interval": "percentile 95%"},
        "controls": {
            "negative": list(NEGATIVE_CONTROLS), "positive": list(POSITIVE_CONTROLS),
            "every_negative_control_gap_is_exactly_zero": neg_ok,
            "every_positive_control_interval_excludes_zero": pos_ok,
            "instrument_valid": neg_ok and pos_ok,
        },
        "predictors": rows,
    }
