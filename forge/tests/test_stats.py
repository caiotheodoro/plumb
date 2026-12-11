from __future__ import annotations

import numpy as np

from plumb_forge.score import summarize
from plumb_forge.stats import (
    bootstrap_metrics,
    hierarchical_bootstrap_diff,
    holm,
    holm_fixed_width,
    paired_metric_bootstrap,
    percentile_ci,
    score_row_arrays,
    two_level_bootstrap,
    vectorized_row_bootstrap,
)


def test_holm_known_values():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_percentile_ci_endpoint_order():
    assert percentile_ci([0.0] * 250 + [1.0] * 750) == (0.0, 1.0)


def row(caught, total, emitted):
    return {
        "caught": caught, "total": total, "fp": 0.0, "parsed": 1.0,
        "emitted": emitted, "high_caught": caught, "high_total": total,
        "exact_hit": caught, "exact_total": total,
    }


def rows():
    return [row(1.0, 1.0, 1.0), row(0.0, 1.0, 0.0), row(0.5, 1.0, 1.0)]


def test_bootstrap_metrics_point_matches_summarize():
    out = bootstrap_metrics(rows(), resamples=20, seed=11)
    point = summarize(rows())
    assert out["severity_weighted_recall"]["point"] == point["severity_weighted_recall"]
    assert out["precision"]["point"] == point["precision"]


def test_paired_bootstrap_seed_reproduces_bytes_of_numbers():
    a = rows()
    b = [dict(r, caught=0.0) for r in rows()]
    assert paired_metric_bootstrap(a, b, resamples=20, seed=11) == paired_metric_bootstrap(a, b, resamples=20, seed=11)


def test_vectorized_bootstrap_shapes_and_determinism():
    da, db = vectorized_row_bootstrap(rows(), rows(), resamples=20, seed=11)
    assert da.shape == db.shape == (20,)
    da2, db2 = vectorized_row_bootstrap(rows(), rows(), resamples=20, seed=11)
    np.testing.assert_array_equal(da, da2)
    np.testing.assert_array_equal(db, db2)


def test_score_row_arrays_fields():
    c, t, v = score_row_arrays(rows())
    assert c.tolist() == [1.0, 0.0, 0.5]
    assert t.tolist() == [1.0, 1.0, 1.0]
    assert v.tolist() == [1.0, 0.0, 1.0]


def test_hierarchical_bootstrap_deterministic():
    rows_a = [{"seed": 1, "caught": 1.0, "total": 1.0}, {"seed": 2, "caught": 0.0, "total": 1.0}]
    rows_b = [{"seed": 1, "caught": 0.0, "total": 1.0}, {"seed": 2, "caught": 0.0, "total": 1.0}]
    one = hierarchical_bootstrap_diff(rows_a, rows_b, resamples=20, seed=11)
    two = hierarchical_bootstrap_diff(rows_a, rows_b, resamples=20, seed=11)
    assert one == two


def test_two_level_bootstrap_values_are_task_mean_scale():
    cells = np.array([[1.0, 0.0], [0.0, 1.0]])
    floor = np.zeros(2)
    draws = two_level_bootstrap(cells, floor, resamples=20, seed=11)
    again = two_level_bootstrap(cells, floor, resamples=20, seed=11)
    np.testing.assert_array_equal(draws, again)
    assert draws.shape == (20,)
    assert np.all((0.0 <= draws) & (draws <= 1.0))
    assert abs(float(draws.mean())) <= 1.0


def test_frozen_v06_names_are_shared_home_bindings_with_exact_draws():
    """The compatibility names use the shared implementations and pinned streams."""
    from plumb_forge.v06_analysis import hierarchical_bootstrap_diff as frozen_bootstrap
    from plumb_forge.v06_analysis import holm4
    from plumb_forge.v06_leak import holm_adjust

    pvals = {"z": 0.2, "a": 0.01, "m": 0.04, "b": 0.03}
    assert frozen_bootstrap is hierarchical_bootstrap_diff
    assert holm_adjust is holm
    assert holm4(pvals) == holm_fixed_width(pvals, 4) == {"a": 0.04, "b": 0.09, "m": 0.09, "z": 0.2}
    rows_a = [
        {"seed": 1, "caught": 1.0, "total": 2.0},
        {"seed": 2, "caught": 0.0, "total": 2.0},
    ]
    rows_b = [
        {"seed": 1, "caught": 0.5, "total": 2.0},
        {"seed": 2, "caught": 0.0, "total": 2.0},
    ]
    assert hierarchical_bootstrap_diff(rows_a, rows_b, resamples=25, seed=11) == {
        "mean": 0.15,
        "ci95": [0.0, 0.25],
        "resamples": 25,
        "clustering": "seed then task hierarchical bootstrap",
    }
