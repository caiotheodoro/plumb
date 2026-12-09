"""Benchmark v0.2: gold figures carry cents; scoring paths re-gold stale files."""

import inspect
import random
import re

import pytest

from plumb_forge import BENCHMARK_VERSION, generate
from plumb_forge import verify as verify_mod
from plumb_forge.schema import ExceptionType
from plumb_forge.score import _corrected_match, score_predictions, summarize
from plumb_forge.verify import regold, verify

MONEY_TYPES = {ExceptionType.MATH_ERROR, ExceptionType.OVERPAYMENT,
               ExceptionType.CO_EXCEEDED, ExceptionType.TOTAL_MISMATCH,
               ExceptionType.RETAINAGE_ERROR, ExceptionType.PRIOR_PAYMENT_ERROR,
               ExceptionType.WAIVER_MISSING}


def _tasks(n=200, seed=777):
    rng = random.Random(seed)
    return [generate.task(rng, seed, n_exceptions=rng.choice([0, 1, 1, 2]),
                          difficulty=round(rng.random(), 2)) for _ in range(n)]


@pytest.fixture(scope="module")
def tasks():
    return _tasks()


def test_verify_source_has_no_g_format():
    assert ":g}" not in inspect.getsource(verify_mod)
    assert BENCHMARK_VERSION == "0.2"


def test_gold_money_strings_are_cent_exact(tasks):
    n = 0
    for t in tasks:
        for e in t.expected.exceptions:
            if e.type not in MONEY_TYPES:
                continue
            for s in (e.observed, e.corrected, e.correction):
                assert "e+" not in s
            nums = re.findall(r"-?\d+(?:\.\d+)?", e.corrected)
            assert nums, e
            for x in nums:
                assert re.fullmatch(r"-?\d+\.\d{2}", x), (e.type, e.corrected)
                n += 1
    assert n > 100


def test_summary_gold_figures_equal_the_recomputed_truth(tasks):
    """Independent recompute (CONTRACTS §3) for the two summary checks."""
    seen = 0
    for t in tasks:
        p, c = t.payapp, t.context
        for e in t.expected.exceptions:
            if e.type == ExceptionType.RETAINAGE_ERROR:
                truth = round(p.completed_stored * c.retainage_pct, 2)
            elif e.type == ExceptionType.PRIOR_PAYMENT_ERROR:
                truth = round(p.completed_stored - p.less_retainage
                              - p.prior_payments, 2)
            else:
                continue
            assert _corrected_match(e.corrected, f"{truth:.2f}")
            seen += 1
    assert seen > 20


def test_large_amount_keeps_cents():
    """The v0.1 failure, pinned: 71094.29 printed as '71094.3'."""
    assert verify_mod._money(71094.29) == "71094.29"
    assert verify_mod._money(3110470.89) == "3110470.89"
    assert not _corrected_match(f"{71094.29:g}", "71094.29")


def _stale(t):
    """Rewrite a task's gold the way benchmark v0.1 stored it."""
    t = t.model_copy(deep=True)
    for e in t.expected.exceptions:
        for f in ("observed", "corrected", "correction"):
            setattr(e, f, re.sub(r"-?\d+\.\d{2}\b",
                                 lambda m: f"{float(m.group()):g}",
                                 getattr(e, f)))
    return t


def test_regold_refreshes_stale_gold_and_keeps_types(tasks):
    stale = [_stale(t) for t in tasks]
    n = regold(stale)
    assert n > 0
    for s, t in zip(stale, tasks, strict=False):
        assert s.expected == t.expected
    assert regold(stale) == 0  # idempotent


def test_regold_refuses_to_relabel(tasks):
    t = next(t for t in tasks if t.expected.exceptions).model_copy(deep=True)
    t.expected.exceptions = []
    t.expected.verdict = "PASS"
    with pytest.raises(ValueError):
        regold([t])
    kept: list[str] = []
    assert regold([t], kept) == 0
    assert kept == [t.task_id] and t.expected.exceptions == []


def test_verdict_accuracy_and_n_emitted():
    flag = next(t for t in _tasks(30) if t.expected.verdict == "FLAG")
    ok = next(t for t in _tasks(30) if t.expected.verdict == "PASS")
    empty = verify(ok.payapp, ok.context)
    rows = [score_predictions(flag.expected, flag.expected),   # FLAG, right
            score_predictions(flag.expected, empty),           # FLAG, missed
            score_predictions(ok.expected, empty),             # PASS, right
            score_predictions(ok.expected, flag.expected),     # PASS, flagged
            score_predictions(ok.expected, None)]              # unparsed
    s = summarize(rows)
    assert s["verdict_accuracy"] == 2 / 5
    assert s["flag_rate"] == 2 / 5
    always_pass = summarize([score_predictions(flag.expected, empty),
                             score_predictions(ok.expected, empty)])
    # Precision is undefined, not vacuously perfect, when nothing is emitted;
    # machine-readable summaries expose that as JSON null plus n_emitted=0.
    assert always_pass["precision"] is None and always_pass["n_emitted"] == 0.0
    import json
    assert '"precision": null' in json.dumps(always_pass)
    legacy = summarize([score_predictions(flag.expected, empty),
                        score_predictions(ok.expected, empty)],
                       legacy_vacuous_precision=True)
    assert legacy["precision"] == 1.0  # only for frozen scorer-2 artifacts
