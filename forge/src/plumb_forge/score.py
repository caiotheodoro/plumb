"""Scoring per CONTRACTS.md §2.

`SCORER_VERSION` 3: scorer 2's one-to-one true-positive rule plus the
correction that aggregate precision is undefined (null), not 1.0, when no
prediction is emitted. Historical artifacts can be reproduced only through
the explicit legacy compatibility flag.
"""

from __future__ import annotations

import re

from .schema import SEVERITY_WEIGHTS, ExceptionType, Severity, Verdict
from .verify import types_of

_HIGH = Severity.HIGH
SCORER_VERSION = 3


def _nums(s: str) -> list[float]:
    """Numeric values in a corrected/observed figure string, canonicalized."""
    return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))]


def _corrected_match(a: str, b: str, tol: float = 0.005) -> bool:
    na, nb = _nums(a), _nums(b)
    if not na or not nb:
        return a.strip() == b.strip()
    if len(na) != len(nb):
        return False
    return all(abs(x - y) <= tol for x, y in zip(na, nb, strict=False))


def _caught(e, pred_types, pred_sev):
    """CONTRACTS §2: caught iff type matches; HIGH classes also match severity."""
    if e.type not in pred_types:
        return False
    if e.severity == _HIGH:
        return e.severity in pred_sev.get(e.type, set())
    return True


def missed_exceptions(expected: Verdict, predicted: Verdict | None) -> list:
    """Expected exceptions not caught under CONTRACTS §2 (the recall rule)."""
    if predicted is None:
        return list(expected.exceptions)
    pred = {(e.type, e.severity) for e in predicted.exceptions}
    pred_types = {t for t, _ in pred}
    pred_sev: dict = {}
    for t, s in pred:
        pred_sev.setdefault(t, set()).add(s)
    return [e for e in expected.exceptions
            if not _caught(e, pred_types, pred_sev)]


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
    assert predicted is not None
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
    # Precision: (emitted - fp) / emitted (CONTRACTS §2, scorer 2). Emitted
    # counts every predicted instance. A predicted instance is a true
    # positive only when it is matched one-to-one with an expected exception
    # of the same type (HIGH: same severity too); every instance beyond that
    # is a false positive. Scorer 1 tested "matches some expected
    # exception", so k copies of one correct type were k true positives and
    # repetition raised precision (docs/DECISIONS.md R13).
    emitted = float(len(predicted.exceptions))
    free = list(expected.exceptions)
    fp = 0
    for p in predicted.exceptions:
        for i, e in enumerate(free):
            if e.type == p.type and (e.severity != _HIGH
                                     or e.severity == p.severity):
                del free[i]
                break
        else:
            fp += 1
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


def summarize(results: list[dict[str, float]],
              legacy_vacuous_precision: bool = False) -> dict[str, float | None]:
    """Aggregate per-task score rows.

    `legacy_vacuous_precision` exists only to reproduce historical artifacts
    written before the zero-emission precision correction. New scoring must
    use the default: undefined precision is null, never 1.0.
    """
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
        # With zero emitted predictions the ratio is undefined, not perfect:
        # serializing 1.0 paid an always-PASS predictor a precision it never
        # demonstrated. JSON consumers see null here; `n_emitted` is the
        # machine-readable reason.
        "precision": ((emitted - fp) / emitted if emitted else
                      (1.0 if legacy_vacuous_precision else None)),
        "corrected_figure_exact_match": sum(r["exact_hit"] for r in results) / exact_w
        if exact_w else 1.0,
        "n_exception_tasks": float(sum(1 for r in results if r["total"] > 0)),
        "false_positives_per_task": fp / n,
        # Additions (2026 refinement pass; see docs/DECISIONS.md).
        # `n_emitted` is the machine-readable reason precision is null.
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
    for e, p in zip(expected, predicted, strict=False):
        if cls in types_of(e):
            denom += 1
            if p is not None and cls in types_of(p):
                caught += 1
    return caught / denom if denom else 1.0


# --- located scoring (docs/DECISIONS.md 2026-12-02, R10) -------------------
# `score_predictions` matches exception type (and severity for HIGH) only: a
# prediction that names the wrong line, or whose `verdict` string contradicts
# its own exception list, loses nothing. The functions below add the checks
# without touching the registered metrics, so every earlier row still means
# what it meant. They are additive and reported beside, never instead of,
# the CONTRACTS §2 numbers.

def _norm(s: str) -> str:
    return " ".join(str(s).casefold().split())


def _located(e, p) -> bool:
    """Prediction `p` names expected exception `e` at the right place: type
    matches, severity matches (every class, not only HIGH), and `line`
    equals the gold `line` up to case and whitespace."""
    return (p.type == e.type and p.severity == e.severity
            and _norm(p.line) == _norm(e.line))


def score_located(expected: Verdict, predicted: Verdict | None) -> dict[str, float]:
    """Located recall / precision and verdict-field checks for one task.

    - `located_caught`: severity weight of expected exceptions matched by a
      distinct prediction with the same type, severity and line (one
      prediction can pay for one expected exception only).
    - `located_fp`: predictions left unmatched.
    - `verdict_field_correct`: the predicted `verdict` STRING equals the
      gold one (the registered verdict accuracy ignores the string).
    - `verdict_consistent`: the string agrees with the prediction's own
      exception list (FLAG iff it lists at least one).
    """
    total = sum(SEVERITY_WEIGHTS[e.severity] for e in expected.exceptions)
    if predicted is None:
        return {"total": total, "located_caught": 0.0, "located_fp": 0.0,
                "emitted": 0.0, "parsed": 0.0, "verdict_field_correct": 0.0,
                "verdict_consistent": 0.0}
    free = list(predicted.exceptions)
    caught = 0.0
    for e in expected.exceptions:
        for i, p in enumerate(free):
            if _located(e, p):
                caught += SEVERITY_WEIGHTS[e.severity]
                del free[i]
                break
    said_flag = predicted.verdict == "FLAG"
    return {"total": total, "located_caught": caught,
            "located_fp": float(len(free)),
            "emitted": float(len(predicted.exceptions)), "parsed": 1.0,
            "verdict_field_correct": float(predicted.verdict == expected.verdict),
            "verdict_consistent": float(
                predicted.verdict in ("PASS", "FLAG")
                and said_flag == bool(predicted.exceptions))}


def summarize_located(rows: list[dict[str, float]]) -> dict[str, float | None]:
    n = len(rows)
    if not n:
        return {}
    total = sum(r["total"] for r in rows)
    emitted = sum(r["emitted"] for r in rows)
    fp = sum(r["located_fp"] for r in rows)
    return {
        "located_recall": sum(r["located_caught"] for r in rows) / total
        if total else 1.0,
        # None, not 1.0, when nothing is emitted: an always-PASS predictor
        # has no precision.
        "located_precision": (emitted - fp) / emitted if emitted else None,
        "verdict_field_accuracy": sum(r["verdict_field_correct"] for r in rows) / n,
        "verdict_consistency": sum(r["verdict_consistent"] for r in rows) / n,
    }
