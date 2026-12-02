"""Scoring per CONTRACTS.md §2."""

from __future__ import annotations

import re

from .schema import SEVERITY_WEIGHTS, ExceptionType, Severity, Verdict
from .verify import types_of

_HIGH = Severity.HIGH


def _nums(s: str) -> list[float]:
    """Numeric values in a corrected/observed figure string, canonicalized."""
    return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))]


def _corrected_match(a: str, b: str, tol: float = 0.005) -> bool:
    na, nb = _nums(a), _nums(b)
    if not na or not nb:
        return a.strip() == b.strip()
    if len(na) != len(nb):
        return False
    return all(abs(x - y) <= tol for x, y in zip(na, nb))


def _caught(e, pred_types, pred_sev):
    """CONTRACTS §2: caught iff type matches; HIGH classes also match severity."""
    if e.type not in pred_types:
        return False
    if e.severity == _HIGH:
        return e.severity in pred_sev.get(e.type, set())
    return True


def score_predictions(expected: Verdict, predicted: Verdict | None) -> dict[str, float]:
    parsed = predicted is not None
    # Denominators always count the expected exceptions, even when the model
    # fails to parse — otherwise refusing to answer could inflate recall.
    total = sum(SEVERITY_WEIGHTS[e.severity] for e in expected.exceptions)
    high_total = sum(SEVERITY_WEIGHTS[e.severity] for e in expected.exceptions
                     if e.severity == _HIGH)
    exact_total = sum(SEVERITY_WEIGHTS[e.severity] for e in expected.exceptions)
    if not parsed:
        return {"caught": 0.0, "total": total, "fp": 0.0, "parsed": 0.0,
                "emitted": 0.0, "precision": 0.0, "high_total": high_total,
                "high_caught": 0.0, "exact_total": exact_total, "exact_hit": 0.0}
    pred = {(e.type, e.severity) for e in predicted.exceptions}
    pred_types = {t for t, _ in pred}
    pred_sev: dict = {}
    for t, s in pred:
        pred_sev.setdefault(t, set()).add(s)
    caught = 0.0
    high_caught = 0.0
    for e in expected.exceptions:
        if _caught(e, pred_types, pred_sev):
            caught += SEVERITY_WEIGHTS[e.severity]
            if e.severity == _HIGH:
                high_caught += SEVERITY_WEIGHTS[e.severity]
    # Precision: caught / emitted (CONTRACTS §2). Emitted counts every
    # predicted exception instance (a model emitting the same exception on
    # multiple lines is not "more precise"); FP = predicted instance that
    # matches no expected exception.
    emitted = float(len(predicted.exceptions))
    fp = sum(1 for p in predicted.exceptions
             if not _pred_matches_expected(p.type, p.severity, expected))
    precision = ((emitted - fp) / emitted) if emitted else 0.0
    # Corrected-figure exact match (README target): per expected exception,
    # the predicted exception of matching type/severity has a matching
    # corrected figure.
    exact_hit = 0.0
    for e in expected.exceptions:
        cands = [p for p in predicted.exceptions
                 if p.type == e.type and (e.severity != _HIGH or p.severity == e.severity)]
        if cands and any(_corrected_match(e.corrected, p.corrected) for p in cands):
            exact_hit += SEVERITY_WEIGHTS[e.severity]
    return {"caught": caught, "total": total, "fp": fp, "parsed": 1.0,
            "emitted": emitted, "precision": precision,
            "high_total": high_total, "high_caught": high_caught,
            "exact_total": exact_total, "exact_hit": exact_hit}


def _pred_matches_expected(t, s, expected: Verdict) -> bool:
    """A predicted (type, severity) is a true positive iff it catches some
    expected exception (type match; HIGH also requires severity match)."""
    for e in expected.exceptions:
        if e.type == t and (e.severity != _HIGH or e.severity == s):
            return True
    return False


def summarize(results: list[dict[str, float]]) -> dict[str, float]:
    n = len(results)
    if not n:
        return {}
    total_w = sum(r["total"] for r in results)
    high_w = sum(r["high_total"] for r in results)
    exact_w = sum(r["exact_total"] for r in results)
    emitted = sum(r["emitted"] for r in results)
    fp = sum(r["fp"] for r in results)
    return {
        "n_tasks": float(n),
        "parse_rate": sum(r["parsed"] for r in results) / n,
        "severity_weighted_recall": sum(r["caught"] for r in results) / total_w
        if total_w else 1.0,
        "high_recall": sum(r["high_caught"] for r in results) / high_w
        if high_w else 1.0,
        # Precision is a count ratio (CONTRACTS §2): (emitted − fp) / emitted.
        "precision": (emitted - fp) / emitted if emitted else 1.0,
        "corrected_figure_exact_match": sum(r["exact_hit"] for r in results) / exact_w
        if exact_w else 1.0,
        "n_exception_tasks": float(sum(1 for r in results if r["total"] > 0)),
        "false_positives_per_task": fp / n,
        # Additions (2026 refinement pass; see docs/DECISIONS.md). `precision`
        # above is 1.0 when nothing is emitted, so an always-PASS predictor
        # "meets" a precision target; `n_emitted` makes that case visible.
        "n_emitted": float(emitted),
        "verdict_accuracy": sum(verdict_correct(r) for r in results) / n,
        "flag_rate": sum(1 for r in results
                         if r["parsed"] and r["emitted"] > 0) / n,
    }


def verdict_correct(row: dict[str, float]) -> float:
    """Task-level PASS/FLAG correctness, derived from a score row.

    Predicted FLAG iff the parsed prediction emits at least one exception;
    expected FLAG iff the task carries one (`total > 0`). An unparseable
    prediction is wrong. Derived from the row (not the free-text `verdict`
    field) so it can be computed for every stored `results_accum` row.
    """
    if not row["parsed"]:
        return 0.0
    return 1.0 if (row["emitted"] > 0) == (row["total"] > 0) else 0.0


def class_recall(expected: list[Verdict], predicted: list[Verdict | None],
                 cls: ExceptionType) -> float:
    denom = caught = 0
    for e, p in zip(expected, predicted):
        if cls in types_of(e):
            denom += 1
            if p is not None and cls in types_of(p):
                caught += 1
    return caught / denom if denom else 1.0
