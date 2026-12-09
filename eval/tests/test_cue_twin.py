"""docs/V04.json: freshness of the prefix, and the acceptance fields."""

import json
from pathlib import Path

import pytest
from plumb_forge.schema import ExceptionType as T

from plumb_eval import cuetwin
from plumb_eval import floors as F

ROOT = Path(__file__).resolve().parents[2]
COMMITTED = json.loads((ROOT / "docs" / "V04.json").read_text())
PREFIX = COMMITTED["prefix"]["n"]


@pytest.fixture(scope="module")
def v04():
    b = COMMITTED["benchmark"]
    return cuetwin.generate(b["seed"], PREFIX, b["position_seed"], b["cue_seed"])


def test_committed_prefix_matches_a_fresh_run(v04):
    assert F.signature_digest(v04) == COMMITTED["prefix"]["signature_digest_sha256"]
    assert cuetwin.presence_cues(v04) == COMMITTED["prefix"]["presence_cues"]


def test_committed_acceptance_is_recomputable_from_the_committed_rates():
    acc = COMMITTED["acceptance"]
    pc = COMMITTED["v0.4"]["presence_cues"]
    worst = max(abs(pc[c]["tpr_minus_fpr"]) for c in pc)
    assert acc["worst_presence_cue_on_v0.4"] == round(worst, 4)
    assert acc["presence_cues_within_bound"] == (worst <= cuetwin.PRESENCE_J_BOUND)
    assert acc["bound_on_abs_tpr_minus_fpr"] == cuetwin.PRESENCE_J_BOUND
    # the defect v0.4 exists to remove is present on v0.3
    for c in cuetwin.FLOOR_CUES:
        assert COMMITTED["v0.3"]["presence_cues"][c]["tpr_minus_fpr"] == 1.0


def test_the_floor_cues_are_the_ones_the_cue_floors_use(v04):
    for t in v04:
        co = cuetwin.PRESENCE_CUES["co_applied_is_not_zero"][1](t)
        wv = cuetwin.PRESENCE_CUES["waiver_differs_from_amount_due"][1](t)
        assert co == bool(F._cue_co(t)) and wv == bool(F._cue_waiver(t))


def test_rule_comparison_still_decides_both_classes(v04):
    r = cuetwin.rule_comparison(v04)
    for cls in (T.CO_EXCEEDED, T.WAIVER_MISSING):
        assert r[cls.value]["tpr_minus_fpr"] == 1.0


def test_rule_program_and_gold_agree_on_v04(v04):
    assert cuetwin.rounding_audit(v04)["rule_program_disagreements"] == []


def test_stump_search_finds_a_planted_threshold():
    """The single-field search has to be able to find a cue when one is
    there: on v0.3-style contexts the applied amount alone decides."""
    from plumb_forge.generate import benchmark_tasks
    v03 = benchmark_tasks(777, 60, 303)
    best = cuetwin.best_single_field_threshold(v03, T.CO_EXCEEDED)
    assert best["field"] == "max_applied_amount"
    assert best["abs_tpr_minus_fpr"] == 1.0
    assert best["shuffled_labels"]["share_at_or_above_observed"] == 0.0
