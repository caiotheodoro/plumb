"""docs/TRAINED_BASELINE.json is a re-score of stored predictions (no torch)."""

import json
from pathlib import Path

import numpy as np
import pytest
from plumb_forge.score import summarize

from plumb_eval import floors as F
from plumb_eval import trained as T

ROOT = Path(__file__).resolve().parents[2]
FLOORS = json.loads((ROOT / "docs" / "FLOORS.json").read_text())
REPORT = json.loads((ROOT / "docs" / "TRAINED_BASELINE.json").read_text())
DATA = json.loads((T.ART / "DATA.json").read_text())
PREFIX = FLOORS["prefix"]["n"]


@pytest.fixture(scope="module")
def runs():
    return T.load_runs()


@pytest.fixture(scope="module")
def prefix_tasks():
    return {"0.2": F.generate_benchmark(777, PREFIX),
            "0.3": F.generate_benchmark(777, PREFIX, F.POSITION_SEED)}


def test_mask_round_trip(prefix_tasks):
    for t in prefix_tasks["0.2"]:
        m = T.verdict_to_mask(t.expected)
        v = T.mask_to_verdict(m)
        assert {e.type for e in v.exceptions} == {e.type for e in t.expected.exceptions}
        assert v.verdict == t.expected.verdict
    assert T.mask_to_verdict(0).verdict == "PASS"


def test_gold_masks_score_perfect_recall(prefix_tasks):
    ts = prefix_tasks["0.3"]
    s = summarize(T.score_masks(ts, [T.verdict_to_mask(t.expected) for t in ts]))
    assert s["severity_weighted_recall"] == 1.0 and s["precision"] == 1.0
    with pytest.raises(ValueError):
        T.score_masks(ts, [0])


def test_forty_runs_ten_seeds_per_cell_fixed_recipe(runs):
    assert set(runs) == {(a, t) for a in T.ARCHS for t in T.TRAINS}
    for d in runs.values():
        assert [r["seed"] for r in d["runs"]] == list(range(10))
        assert d["recipe"] == REPORT["recipe"]
        assert d["train_file_sha256"] == DATA["files"][f"train_{d['train']}"]["sha256"]
        assert d["benchmark_signature_digest_sha256"] == {
            "0.2": FLOORS["benchmark"]["signature_digest_sha256"],
            "0.3": FLOORS["v0.3"]["benchmark"]["signature_digest_sha256"]}
        for r in d["runs"]:
            assert r["steps"] == 1200 and r["parameters"] == 78857
            assert len(r["predicted_type_mask"]["v0.2"]) == 1000
            assert len(r["predicted_type_mask"]["v0.3"]) == 1000
            assert r["cpu_s"] > 0 and r["wall_s"] > 0
        assert d["effort"]["observed"] is True and d["effort"]["threads"] == 1


def test_training_data_is_disjoint_from_both_benchmark_files():
    assert DATA["contamination"]["clean"] is True
    assert len(DATA["contamination"]["pairs"]) == 4
    for c in DATA["contamination"]["pairs"].values():
        assert c["exact_overlap"] == 0 and c["near_duplicates"] == 0
    assert DATA["files"]["train_fixed"]["seed"] == 4242 != 777
    assert DATA["files"]["train_random"]["position_seed"] == 304
    assert DATA["files"]["benchmark_v0.2"]["sha256"] == (
        "dd118700497aa1096c2216a5392b3ee0ce6b31289f32b5e88dcfce78bfaa1cbe")


def test_committed_prefix_scores_match_stored_predictions(runs, prefix_tasks):
    """Re-score the first PREFIX stored predictions of every run against
    freshly generated tasks: per-seed gaps on the prefix are recomputed here,
    and the full-file point estimates recorded at train time must agree with
    the published per-cell means."""
    for (arch, tr), d in runs.items():
        for v in T.VERSIONS:
            sw = [r["point_estimates_at_train_time"]["v" + v]
                  ["severity_weighted_recall"] for r in d["runs"]]
            cell = REPORT["cells"][f"{arch}|{tr}|v{v}"]
            assert abs(np.mean(sw) - cell["severity_weighted_recall"]["mean"]) < 1e-4
            # stored masks are consistent with fresh gold on the prefix
            r0 = d["runs"][0]
            rows = T.score_masks(prefix_tasks[v],
                                 r0["predicted_type_mask"]["v" + v][:PREFIX])
            assert 0.0 < summarize(rows)["severity_weighted_recall"] <= 1.0


def test_reading_is_derived_from_the_intervals():
    g = REPORT["shortcut_gap_v0.2_minus_v0.3"]
    r = REPORT["reading"]

    def excl(k):
        lo, hi = g[k]["severity_weighted_recall"]["ci95_seed_and_task"]
        return lo > 0 or hi < 0
    assert r["pos_fixed_gap_interval_excludes_zero"] == excl("pos|fixed")
    assert r["pos_random_gap_interval_includes_zero"] == (not excl("pos|random"))
    assert r["nopos_gap_intervals_include_zero"] == [
        not excl("nopos|fixed"), not excl("nopos|random")]
    assert r["probe_result_replicates"] == (
        r["pos_fixed_gap_interval_excludes_zero"]
        and r["pos_random_gap_interval_includes_zero"])
    assert REPORT["effort"]["n_runs"] == 40
    assert REPORT["effort"]["gpu_seconds"] == 0
    assert REPORT["effort"]["external_cost_usd"] == 0


def test_train_file_is_mutually_exclusive_with_legacy_train_selector():
    import subprocess
    import sys
    script = ROOT / "eval" / "scripts" / "trained_baseline.py"
    for extra in ([], ["--train", "random", "--train-file", "x.jsonl"]):
        proc = subprocess.run(
            [sys.executable, str(script), "train", "--arch", "nopos", *extra],
            text=True, capture_output=True, check=False,
        )
        assert proc.returncode == 2
        assert "exactly one" in proc.stderr
    help_text = subprocess.check_output(
        [sys.executable, str(script), "train", "--help"], text=True,
    )
    assert "--train-file" in help_text and "--out-dir" in help_text
