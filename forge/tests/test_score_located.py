"""Located scoring (docs/DECISIONS.md R10): the checks the registered
metrics do not make, and proof that the registered metrics are unchanged."""

from plumb_forge.generate import benchmark_tasks
from plumb_forge.schema import Verdict
from plumb_forge.score import (
    score_located,
    score_predictions,
    summarize,
    summarize_located,
)

TASKS = benchmark_tasks(4243, 150)
FLAGGED = [t for t in TASKS if t.expected.exceptions]


def _loc(preds):
    return summarize_located(
        [score_located(t.expected, p) for t, p in zip(FLAGGED, preds, strict=False)])


def test_gold_is_fully_located():
    m = _loc([t.expected for t in FLAGGED])
    assert m == {"located_recall": 1.0, "located_precision": 1.0,
                 "verdict_field_accuracy": 1.0, "verdict_consistency": 1.0}


def test_wrong_line_keeps_registered_recall_and_loses_located_recall():
    wrong = [Verdict(verdict="FLAG", exceptions=[
        e.model_copy(update={"line": "no such line"})
        for e in t.expected.exceptions]) for t in FLAGGED]
    reg = summarize([score_predictions(t.expected, p)
                     for t, p in zip(FLAGGED, wrong, strict=False)])
    assert reg["severity_weighted_recall"] == 1.0   # the documented blindness
    m = _loc(wrong)
    assert m["located_recall"] == 0.0 and m["located_precision"] == 0.0


def test_inverted_verdict_string_is_seen():
    inv = [Verdict(verdict="PASS", exceptions=t.expected.exceptions)
           for t in FLAGGED]
    m = _loc(inv)
    assert m["located_recall"] == 1.0
    assert m["verdict_field_accuracy"] == 0.0
    assert m["verdict_consistency"] == 0.0


def test_wrong_severity_on_a_medium_class_is_not_located():
    t = next(t for t in FLAGGED
             if any(e.severity.value == "MEDIUM" for e in t.expected.exceptions))
    p = Verdict(verdict="FLAG", exceptions=[
        e.model_copy(update={"severity": "HIGH"}) if e.severity.value == "MEDIUM"
        else e for e in t.expected.exceptions])
    r = score_located(t.expected, p)
    assert r["located_caught"] < r["total"] and r["located_fp"] >= 1


def test_one_prediction_pays_for_one_expected_exception():
    t = FLAGGED[0]
    e = t.expected.exceptions[0]
    gold = Verdict(verdict="FLAG", exceptions=[e, e])
    r = score_located(gold, Verdict(verdict="FLAG", exceptions=[e]))
    assert r["located_caught"] * 2 == r["total"]


def test_parse_miss_and_nothing_emitted():
    t = FLAGGED[0]
    r = score_located(t.expected, None)
    assert r["parsed"] == 0.0 and r["located_caught"] == 0.0
    m = summarize_located([score_located(t.expected, Verdict(verdict="PASS"))])
    assert m["located_precision"] is None and m["located_recall"] == 0.0


def test_line_match_ignores_case_and_spacing_only():
    t = FLAGGED[0]
    p = Verdict(verdict="FLAG", exceptions=[
        e.model_copy(update={"line": "  " + e.line.upper() + " "})
        for e in t.expected.exceptions])
    assert score_located(t.expected, p)["located_caught"] == \
        score_located(t.expected, t.expected)["total"]
