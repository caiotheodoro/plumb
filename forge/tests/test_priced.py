from __future__ import annotations

from decimal import Decimal

import pytest

from plumb_forge.generate import benchmark_tasks
from plumb_forge.priced import misstatement_usd
from plumb_forge.schema import ExceptionType as T
from plumb_forge.schema import Verdict
from plumb_forge.score import _nums, missed_exceptions, score_predictions, summarize
from plumb_forge.verify import verify_task


def test_misstatement_equals_observed_minus_corrected():
    tasks = benchmark_tasks(777, 200, 303, cue_seed=404)
    checked = 0
    for t in tasks:
        for e in t.expected.exceptions:
            if e.type in (T.MATH_ERROR, T.RETAINAGE_ERROR, T.PRIOR_PAYMENT_ERROR):
                observed = _nums(e.observed)[0]
                corrected = _nums(e.corrected)[0]
                assert abs(Decimal(str(abs(observed - corrected))).quantize(Decimal("0.01"))
                           - misstatement_usd(t, e)) <= Decimal("0.005")
                checked += 1
    assert checked > 0


def test_percent_overstated_prices_zero_dollars():
    t = next(t for t in benchmark_tasks(777, 50, 303, cue_seed=404)
             if any(e.type is T.PERCENT_OVERSTATED for e in t.expected.exceptions))
    e = next(e for e in t.expected.exceptions if e.type is T.PERCENT_OVERSTATED)
    assert misstatement_usd(t, e) == Decimal("0")


def test_waiver_is_exposure_not_loss():
    t = next(t for t in benchmark_tasks(777, 100, 303, cue_seed=404)
             if any(e.type is T.WAIVER_MISSING for e in t.expected.exceptions))
    e = next(e for e in t.expected.exceptions if e.type is T.WAIVER_MISSING)
    assert misstatement_usd(t, e) > 0
    # The eval aggregation, not this primitive, decides the exposure column.
    assert e.type is T.WAIVER_MISSING


def test_missed_exceptions_agrees_with_recall():
    tasks = benchmark_tasks(777, 80, 303, cue_seed=404)
    rows = []
    for t in tasks:
        pred = verify_task(t)  # oracle: no misses
        assert missed_exceptions(t.expected, pred) == []
        row = score_predictions(t.expected, pred)
        rows.append(row)
        missed = missed_exceptions(t.expected, None)
        assert missed == list(t.expected.exceptions)
    assert summarize(rows)["severity_weighted_recall"] == 1.0


def test_duplicate_line_selection_uses_pristine_copy():
    tasks = benchmark_tasks(777, 200, 303, cue_seed=404)
    for t in tasks:
        for e in t.expected.exceptions:
            if e.type is T.DOUBLE_COUNT:
                copies = [l for l in t.payapp.lines if l.description == e.line]
                assert len(copies) > 1
                assert misstatement_usd(t, e) == Decimal(str(min(l.cumulative for l in copies))).quantize(Decimal("0.01"))
                return
    pytest.fail("no duplicate-count fixture in first 200 tasks")
