from __future__ import annotations

import importlib.util
from decimal import Decimal
from pathlib import Path

import pytest

from plumb_forge.generate import benchmark_tasks
from plumb_forge.priced import misstatement_usd, priced_totals
from plumb_forge.schema import SEVERITY_WEIGHTS, Verdict
from plumb_forge.schema import ExceptionType as T
from plumb_forge.score import _nums, missed_exceptions, score_predictions, summarize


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
    t = next(t for t in benchmark_tasks(777, 200, 303, cue_seed=404)
             if any(e.type is T.WAIVER_MISSING for e in t.expected.exceptions))

    def misses_only_waiver(task):
        caught = [e.model_copy(deep=True) for e in task.expected.exceptions
                  if e.type is not T.WAIVER_MISSING]
        return Verdict(verdict="FLAG" if caught else "PASS", exceptions=caught)

    missed_usd, unwaived_usd = priced_totals(t, misses_only_waiver(t))
    assert missed_usd == Decimal("0")
    assert unwaived_usd > 0


def _production_floor_predictors():
    """Load the eval floor module without copying its predictor implementations.

    The floor definitions live in `eval/plumb_eval/floors.py` because they are
    report rows, but they depend only on forge primitives. This acceptance test
    intentionally exercises that exact production module rather than a test-local
    imitation.
    """
    path = Path(__file__).resolve().parents[2] / "eval" / "plumb_eval" / "floors.py"
    spec = importlib.util.spec_from_file_location("plumb_eval_floors_for_acceptance", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.predictors(0)


def test_missed_exceptions_agrees_with_recall():
    tasks = benchmark_tasks(777, 200, 303, cue_seed=404)
    predictors = _production_floor_predictors()
    assert set(predictors) == {
        "always_pass", "flag_all", "flag_high", "random_one", "context_only",
        "cues_position_fixed", "cues_position_fixed_plus_sub", "cues_position_blind",
        "oracle", "cent_exact", "oracle_rounded", "oracle_first_last",
    }
    for name, predict in predictors.items():
        rows = []
        missed_weight = 0.0
        expected_weight = 0.0
        for t in tasks:
            pred = predict(t)
            row = score_predictions(t.expected, pred)
            rows.append(row)
            expected_weight += row["total"]
            missed_weight += sum(SEVERITY_WEIGHTS[e.severity]
                                 for e in missed_exceptions(t.expected, pred))
        pooled_recall = 1 - missed_weight / expected_weight if expected_weight else 1.0
        assert pooled_recall == pytest.approx(
            summarize(rows)["severity_weighted_recall"], abs=1e-12
        ), name


def test_duplicate_line_selection_uses_pristine_copy():
    tasks = benchmark_tasks(777, 200, 303, cue_seed=404)
    for t in tasks:
        for e in t.expected.exceptions:
            if e.type is T.DOUBLE_COUNT:
                copies = [ln for ln in t.payapp.lines if ln.description == e.line]
                assert len(copies) > 1
                assert misstatement_usd(t, e) == Decimal(str(min(ln.cumulative for ln in copies))).quantize(Decimal("0.01"))
                return
    pytest.fail("no duplicate-count fixture in first 200 tasks")
