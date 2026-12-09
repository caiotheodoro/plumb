"""Multi-seed held-out leak audit (docs/DECISIONS.md R15, B)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from plumb_eval import cuetwin, leak

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval" / "scripts"))
ART = ROOT / "docs" / "artifacts" / "leak_seeds"
REPORT = ROOT / "docs" / "LEAK_SEEDS.json"


def _x(rng, n, **over):
    x = {f: rng.normal(size=n) for f in leak.FIELDS}
    x.update(over)
    return x


def test_audit_seeds_are_disjoint_from_design_and_benchmark_seeds():
    flat = {s for t in leak.SEEDS for s in t}
    assert len(leak.SEEDS) == 10 and len(flat) == 30
    assert not flat & {s for t in leak.DESIGN_SEEDS for s in t}
    assert not flat & {777, 303, 404, 4242, 304}
    assert leak.BOUND == 0.10


def test_fit_finds_a_planted_threshold_in_either_direction():
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.3
    v = rng.normal(size=400)
    for sign, direction in ((1, ">"), (-1, "<=")):
        planted = np.where(y, sign * (np.abs(v) + 1), -sign * (np.abs(v) + 1))
        rule = leak.fit_stump(_x(rng, 400, waiver_amount=planted), y)
        assert (rule["field"], rule["direction"]) == ("waiver_amount", direction)
        assert rule["j"] == pytest.approx(1.0)
        assert leak.score_stump(rule, {"waiver_amount": planted}, y) == 1.0
        # the same rule where the relation is reversed scores below zero:
        # the held-out statistic is signed
        assert leak.score_stump(rule, {"waiver_amount": -planted}, y) < -0.9


def test_in_sample_is_biased_upward_and_held_out_is_not():
    rng = np.random.default_rng(1)
    ins, out = [], []
    for _ in range(30):
        y1, y2 = rng.random(300) < 0.1, rng.random(300) < 0.1
        x1, x2 = _x(rng, 300), _x(rng, 300)
        rule = leak.fit_stump(x1, y1)
        ins.append(rule["j"])
        out.append(leak.score_stump(rule, x2, y2))
    assert np.mean(ins) > 0.15           # noise alone looks like a cue in sample
    assert abs(np.mean(out)) < 0.05      # and vanishes on another draw


def test_student_t_helpers():
    assert leak._t_quantile(0.975, 9) == pytest.approx(2.2622, abs=1e-3)
    assert leak._t_quantile(0.975, 1) == pytest.approx(12.706, abs=2e-2)
    assert leak._t_cdf(0.0, 5) == 0.5
    s = leak.seed_summary([0.1, 0.2, 0.3])
    assert s["mean"] == 0.2 and s["sd"] == 0.1
    half = 4.3027 * 0.1 / 3 ** 0.5
    assert s["t_interval_95"] == [round(0.2 - half, 4), round(0.2 + half, 4)]


def test_paired_test_is_one_sided():
    a, b = [0.3, 0.25, 0.28, 0.31], [0.02, 0.01, 0.05, 0.0]
    assert leak.paired_one_sided(a, b)["p_one_sided"] < 0.01
    assert leak.paired_one_sided(b, a)["p_one_sided"] > 0.99


def _block(co, wv, cue=(-0.01, 0.01)):
    mk = lambda hi: {"held_out_leave_one_seed_out": {  # noqa: E731
        "t_interval_95": [0.0, hi], "mean": hi / 2}}
    return {"classes": {"CO_EXCEEDED": mk(co), "WAIVER_MISSING": mk(wv)},
            "presence_cues": {"c": {"t_interval_95": list(cue)}}}


def test_reading_follows_the_frozen_rule():
    v04 = _block(0.3, 0.3)
    small, large = {"a": 0.001, "b": 0.2}, {"a": 0.4, "b": 0.5}
    assert leak.verdict(_block(0.05, 0.10), {}, large, v04)["reading"] == "bounded"
    assert leak.verdict(_block(0.05, 0.11), {}, small, v04)["reading"] == \
        "reduced, not bounded"
    assert leak.verdict(_block(0.05, 0.11), {}, large, v04)["reading"] == \
        "not repaired"
    # a held-out mean that grew is never 'reduced'
    assert leak.verdict(_block(0.05, 0.9), {}, small, v04)["reading"] == \
        "not repaired"
    # a presence cue outside the bound blocks 'bounded'
    assert leak.verdict(_block(0.05, 0.05, (-0.2, 0.0)), {}, large,
                        v04)["reading"] == "not repaired"
    assert leak.verdict(v04, None, None, None)["reading"] == "not bounded"


def test_features_round_trip_and_identity_checks():
    seeds = (4247, 308, 409)
    tasks = cuetwin.generate(*seeds[:1], 12, seeds[1], seeds[2], cue_version="0.5")
    ft = leak.features(tasks, seeds)
    leak.check_features(ft, "0.5", seeds, n=12)
    assert ft["fields"]["waiver_amount"] == [
        round(t.context.waiver_amount, 2) for t in tasks]
    with pytest.raises(ValueError):
        leak.check_features(ft, "0.4", seeds, n=12)
    with pytest.raises(ValueError):
        leak.check_features(ft, "0.5", (1, 2, 3), n=12)
    bad = json.loads(json.dumps(ft))
    bad["fields"]["waiver_amount"][0] = float("nan")
    with pytest.raises(ValueError):
        leak.check_features(bad, "0.5", seeds, n=12)


@pytest.fixture(scope="module")
def tables():
    import leak_audit
    return leak_audit.load(ART)


def test_committed_report_is_rebuilt_from_the_committed_tables(tables):
    assert json.loads(REPORT.read_text()) == json.loads(
        json.dumps(leak.build_report(tables)))


def test_committed_tables_are_paired_and_one_regenerates(tables):
    import leak_audit
    for a, b in zip(tables["0.4"], tables["0.5"], strict=False):
        assert a["labels"] == b["labels"]
        assert a["fields"]["current_due"] == b["fields"]["current_due"]
        assert a["fields"]["max_approved_amount"] == b["fields"]["max_approved_amount"]
    assert leak_audit.prefix_matches(tables["0.5"][3], "0.5", leak.SEEDS[3])


def test_report_refuses_unpaired_or_misplaced_tables(tables):
    swapped = {"0.4": tables["0.4"], "0.5": tables["0.5"][::-1]}
    with pytest.raises(ValueError):
        leak.build_report(swapped)
    short = {"0.4": tables["0.4"][:9], "0.5": tables["0.5"]}
    with pytest.raises(ValueError):
        leak.build_report(short)
