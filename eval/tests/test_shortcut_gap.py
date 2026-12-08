"""Cue floors, the position twin's floors, and the shortcut-gap instrument."""

import json
from pathlib import Path

import pytest

from plumb_eval import floors as F
from plumb_eval import gap as G

ROOT = Path(__file__).resolve().parents[2]
FLOORS = json.loads((ROOT / "docs" / "FLOORS.json").read_text())
GAP = json.loads((ROOT / "docs" / "SHORTCUT_GAP.json").read_text())
PREFIX = FLOORS["prefix"]["n"]
SEED = FLOORS["benchmark"]["seed"]
POS = FLOORS["v0.3"]["benchmark"]["position_seed"]


@pytest.fixture(scope="module")
def fixed():
    return F.generate_benchmark(SEED, PREFIX)


@pytest.fixture(scope="module")
def twin():
    return F.generate_benchmark(SEED, PREFIX, POS)


def test_committed_v03_prefix_matches_a_fresh_run(twin):
    block = FLOORS["v0.3"]["prefix"]
    assert POS == F.POSITION_SEED == 303
    assert F.signature_digest(twin) == block["signature_digest_sha256"]
    assert F.run_floors(twin, FLOORS["random_one_seed"],
                        legacy_vacuous_precision=True) == block["floors"]
    assert F.gold_figure_audit(twin) == block["gold_figure_audit"]


def test_pairing_audit_on_the_prefix(fixed, twin):
    a = F.pairing_audit(fixed, twin)
    assert a["same_task_ids_in_order"] is True
    assert a["tasks_with_equal_gold_type_multiset"] == PREFIX
    assert a["stored_gold_equals_fresh_oracle"] == PREFIX
    assert a["tasks_whose_content_signature_differs"] > 0
    full = FLOORS["v0.3"]["pairing_with_v0.2"]
    assert full["tasks_with_equal_gold_type_multiset"] == full["n"] == 1000
    assert full["stored_gold_equals_fresh_oracle"] == 1000


def test_cue_floors_never_emit_a_wrong_type(fixed, twin):
    for tasks in (fixed, twin):
        fl = F.run_floors(tasks, 0)
        for name in F.CUE_FLOORS:
            assert fl[name]["precision"] == 1.0, name


def test_position_blind_cues_score_the_same_on_both_files(fixed, twin):
    """They read no line index, so moving the injection cannot move them."""
    a, b = F.run_floors(fixed, 0), F.run_floors(twin, 0)
    assert a["cues_position_blind"] == b["cues_position_blind"]
    for name in ("always_pass", "flag_all", "flag_high", "context_only",
                 "oracle", "cent_exact"):
        assert a[name] == b[name], name
    full2, full3 = FLOORS["floors"], FLOORS["v0.3"]["floors"]
    assert full2["cues_position_blind"] == full3["cues_position_blind"]


def test_position_fixed_cues_lose_on_the_twin(fixed, twin):
    a, b = F.run_floors(fixed, 0), F.run_floors(twin, 0)
    for name in ("cues_position_fixed", "cues_position_fixed_plus_sub",
                 "oracle_first_last"):
        assert a[name]["severity_weighted_recall"] > \
            b[name]["severity_weighted_recall"] + 0.1, name


def test_best_cheap_floor_reads_no_gold():
    for block in (FLOORS, FLOORS["v0.3"]):
        best = block["best_cheap_floor"]
        assert not best["predictor"].startswith(("oracle", "cent_exact"))
        assert best["verdict_accuracy"] == max(
            v["verdict_accuracy"] for k, v in block["floors"].items()
            if not k.startswith(("oracle", "cent_exact")))


def test_gap_report_on_the_prefix(fixed, twin):
    rep = G.build_report(fixed, twin)
    assert rep["controls"]["instrument_valid"] is True
    for name in G.NEGATIVE_CONTROLS:
        p = rep["predictors"][name]
        assert p["severity_weighted_recall"]["exactly_zero"] is True, name
        assert p["verdict_accuracy"]["exactly_zero"] is True, name
        assert p["tasks_with_a_different_score_row"] == 0, name
    for name in G.POSITIVE_CONTROLS:
        s = rep["predictors"][name]["severity_weighted_recall"]
        assert s["gap"] > 0 and s["ci95"][0] > 0, name


def test_paired_gap_arithmetic():
    def row(caught, total, emitted):
        return {"caught": caught, "total": total, "emitted": emitted, "parsed": 1.0}
    g = G.paired_gap([row(3, 3, 1), row(1, 2, 1)], [row(0, 3, 0), row(1, 2, 1)],
                     resamples=200)
    assert g["severity_weighted_recall"]["gap"] == round(4 / 5 - 1 / 5, 4)
    assert g["verdict_accuracy"]["gap"] == 0.5
    assert g["tasks_with_a_different_score_row"] == 1
    assert g["severity_weighted_recall"]["exactly_zero"] is False


def test_committed_gap_report_is_internally_consistent():
    assert GAP["controls"]["instrument_valid"] is True
    assert GAP["signature_digest_sha256"] == {
        "0.2": FLOORS["benchmark"]["signature_digest_sha256"],
        "0.3": FLOORS["v0.3"]["benchmark"]["signature_digest_sha256"]}
    assert GAP["bootstrap"] == {"unit": "task", "resamples": 10000, "seed": 11,
                                "interval": "percentile 95%"}
    for name, p in GAP["predictors"].items():
        for v, block in (("v0.2", FLOORS), ("v0.3", FLOORS["v0.3"])):
            assert p["severity_weighted_recall"][v] == round(
                block["floors"][name]["severity_weighted_recall"], 4), (name, v)
            assert p["verdict_accuracy"][v] == round(
                block["floors"][name]["verdict_accuracy"], 4), (name, v)
