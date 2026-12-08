"""Bootstrap CIs over per-task score_predictions rows (publication §11.1)."""

from __future__ import annotations

from plumb_curriculum.intervals import bootstrap_metrics


def _row(caught=1.0, total=1.0, parsed=1.0, emitted=1.0, fp=0.0,
         high_caught=0.0, high_total=0.0, exact_hit=0.0, exact_total=1.0):
    return {
        "caught": caught, "total": total, "parsed": parsed,
        "emitted": emitted, "fp": fp, "precision": 0.0,
        "high_caught": high_caught, "high_total": high_total,
        "exact_hit": exact_hit, "exact_total": exact_total,
    }


def test_bootstrap_metrics_point_matches_summarize():
    rows = [_row(caught=1.0, total=1.0) for _ in range(20)] + [
        _row(caught=0.0, total=1.0) for _ in range(20)]
    out = bootstrap_metrics(rows, resamples=200, seed=11)
    assert out["severity_weighted_recall"]["point"] == 0.5
    lo, hi = out["severity_weighted_recall"]["ci95"]
    assert lo < 0.5 < hi
    assert out["n"] == 40
    assert out["resamples"] == 200
    assert out["seed"] == 11


def test_zero_emission_precision_is_null_not_a_bootstrap_crash():
    rows = [_row(total=0.0, emitted=0.0, exact_total=0.0) for _ in range(8)]
    out = bootstrap_metrics(rows, resamples=50, seed=11)
    assert out["precision"]["point"] is None
    assert out["precision"]["ci95"] == [None, None]
    assert out["precision"]["n_defined_resamples"] == 0
