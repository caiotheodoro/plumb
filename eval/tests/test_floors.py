"""Floors and instrument controls: invariants, and docs/FLOORS.json freshness."""

import json
import warnings
from pathlib import Path

import pytest

from plumb_eval import floors as F
from plumb_eval.harness import load_tasks

ROOT = Path(__file__).resolve().parents[2]
COMMITTED = json.loads((ROOT / "docs" / "FLOORS.json").read_text())
PREFIX = COMMITTED["prefix"]["n"]


@pytest.fixture(scope="module")
def tasks():
    return F.generate_benchmark(COMMITTED["benchmark"]["seed"], PREFIX)


@pytest.fixture(scope="module")
def floors(tasks):
    return F.run_floors(tasks, COMMITTED["random_one_seed"],
                        legacy_vacuous_precision=True)


def test_committed_prefix_matches_a_fresh_run(tasks, floors):
    """A generator, oracle or scorer change cannot leave FLOORS.json stale."""
    assert F.signature_digest(tasks) == COMMITTED["prefix"]["signature_digest_sha256"]
    assert floors == COMMITTED["prefix"]["floors"]
    assert F.gold_figure_audit(tasks) == COMMITTED["prefix"]["gold_figure_audit"]


def test_floor_invariants(tasks, floors):
    flag_fraction = sum(1 for t in tasks if t.expected.verdict == "FLAG") / len(tasks)
    assert floors["flag_all"]["severity_weighted_recall"] == 1.0
    assert floors["flag_all"]["verdict_accuracy"] == flag_fraction
    assert floors["flag_high"]["high_recall"] == 1.0
    assert floors["always_pass"]["false_positives_per_task"] == 0.0
    assert floors["always_pass"]["n_emitted"] == 0.0
    assert floors["always_pass"]["verdict_accuracy"] == round(1 - flag_fraction, 6)
    assert floors["context_only"]["precision"] == 1.0
    for k in ("severity_weighted_recall", "high_recall", "precision",
              "corrected_figure_exact_match", "verdict_accuracy"):
        assert floors["oracle"][k] == 1.0


def test_independent_cent_exact_reviewer_scores_one(tasks, floors):
    """The v0.1 defect: this was 0.289 on the full benchmark."""
    assert F.gold_figure_audit(tasks)["rejecting_true_value"] == 0
    assert floors["cent_exact"]["corrected_figure_exact_match"] == 1.0


def test_full_report_internal_consistency():
    full = COMMITTED["floors"]
    assert COMMITTED["benchmark"]["n"] == 1000
    assert full["flag_all"]["verdict_accuracy"] == COMMITTED["benchmark"]["n_flag"] / 1000
    assert full["cent_exact"]["corrected_figure_exact_match"] == 1.0
    assert COMMITTED["gold_figure_audit"]["rejecting_true_value"] == 0


def test_load_tasks_regolds_a_v01_file(tmp_path, tasks):
    import re
    stale = []
    for t in tasks[:40]:
        t = t.model_copy(deep=True)
        for e in t.expected.exceptions:
            e.corrected = re.sub(r"-?\d+\.\d{2}\b",
                                 lambda m: f"{float(m.group()):g}", e.corrected)
        stale.append(t)
    p = tmp_path / "v01.jsonl"
    p.write_text("".join(t.model_dump_json() + "\n" for t in stale))
    with pytest.warns(UserWarning, match="stale"):
        loaded = load_tasks(p)
    assert [t.expected for t in loaded] == [t.expected for t in tasks[:40]]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        kept = load_tasks(p, regold_stale=False)
    assert [t.expected for t in kept] == [t.expected for t in stale]
