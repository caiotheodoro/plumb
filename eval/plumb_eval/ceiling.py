"""Perfect-extraction ceiling control (issue #23, R39).

The H2H ceiling: the gold ``PayApplication`` through the oracle under the
task's own rounding rule, scored by ``score_predictions``. It must score
verdict accuracy 1.0 by construction. This is a pipeline correctness test,
not a result: a reading below 1.0 is a harness defect (or a rounding-rule
bug of the kind R39 fixes), never evidence about any arm.

A perfect extraction round-trips the printed fields exactly, so this
forge-side path is identical by construction to ``oracle_from_extraction``
over a perfect extraction; ``model/tests/test_extract.py`` proves that
equivalence on decimal-rounding versions.

Fail closed: empty or absent task input raises ``CeilingInputError``
rather than producing a vacuous 1.0 over zero forms.
"""

from __future__ import annotations


class CeilingInputError(ValueError):
    """The ceiling control was given no tasks; there is nothing to verify."""


def ceiling_rows(tasks) -> list[dict]:
    """One score row per task: gold pay app -> oracle -> scorer.

    Raises `CeilingInputError` on empty input - a control that passes over
    zero forms is not a control.
    """
    from plumb_forge.score import score_predictions
    from plumb_forge.verify import verify
    from plumb_forge.version import task_rounding

    tasks = list(tasks)
    if not tasks:
        raise CeilingInputError(
            "ceiling control received no tasks; a vacuous pass is not a control")
    rows = []
    for t in tasks:
        verdict = verify(t.payapp, t.context, task_rounding(t))
        rows.append({
            "task_id": t.task_id,
            "score": score_predictions(t.expected, verdict),
            "oracle_types": [e.type.value for e in verdict.exceptions],
            "expected_types": [e.type.value for e in t.expected.exceptions],
        })
    return rows


def verdict_accuracy(rows: list[dict]) -> float:
    """Mean `verdict_correct` over ceiling rows - the H2H primary metric.

    Uses the scorer's own `verdict_correct` so the control is exactly the
    registered-metric definition, not a re-derivation of it.
    """
    from plumb_forge.score import verdict_correct
    if not rows:
        raise CeilingInputError(
            "verdict accuracy over zero rows is undefined, not 1.0")
    return sum(verdict_correct(r["score"]) for r in rows) / len(rows)
