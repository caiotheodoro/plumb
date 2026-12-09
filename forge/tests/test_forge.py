"""Plumb forge tests: oracle, generator gate, scoring, contamination."""

import random

from plumb_forge import contamination, generate
from plumb_forge.schema import Exception_, ExceptionType, Severity, Verdict
from plumb_forge.score import score_predictions, summarize
from plumb_forge.verify import oracle_gate, verify


def test_pass_app_fires_nothing():
    rng = random.Random(1)
    t = generate.task(rng, seed=7, n_exceptions=0)
    assert t.expected.verdict == "PASS"
    assert oracle_gate(t.payapp, t.context, set())


def test_every_exception_type_reachable():
    rng = random.Random(42)
    seen = set()
    for _ in range(600):
        t = generate.task(rng, seed=42, n_exceptions=1)
        got = {e.type for e in t.expected.exceptions}
        seen |= got
        assert oracle_gate(t.payapp, t.context, got)
    for et in ExceptionType:
        if et == ExceptionType.PERCENT_INCONSISTENT:
            continue  # v0.6-only; never injected into historical versions
        assert et in seen, et


def test_scoring():
    e = Exception_(type=ExceptionType.MATH_ERROR, severity=Severity.HIGH, line="x",
                   observed="o", corrected="c", citation="", correction="")
    exp = Verdict(verdict="FLAG", exceptions=[e])
    r = summarize([score_predictions(exp, Verdict(verdict="FLAG", exceptions=[e])),
                   score_predictions(exp, Verdict(verdict="PASS", exceptions=[]))])
    assert r["severity_weighted_recall"] == 0.5


def test_deterministic_same_seed():
    rng1, rng2 = random.Random(123), random.Random(123)
    t1 = generate.task(rng1, seed=7, n_exceptions=2)
    t2 = generate.task(rng2, seed=7, n_exceptions=2)
    assert t1.signature == t2.signature
    assert verify(t1.payapp, t1.context) == verify(t2.payapp, t2.context)


def test_contamination_roc():
    rng = random.Random(11)
    train = [generate.task(rng, seed=7, n_exceptions=1) for _ in range(20)]
    ev = [generate.task(rng, seed=8, n_exceptions=1) for _ in range(20)]
    index = contamination.build_train_index(train)
    assert contamination.probe(index, ev)["n_leaked"] == 0
    leaked_index = dict(index)
    leaked_index[ev[0].signature] = "LEAK"
    assert contamination.probe(leaked_index, ev)["n_leaked"] == 1
