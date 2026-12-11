from __future__ import annotations

import numpy as np
import pytest

from plumb_forge.score import summarize
from plumb_forge.stats import (
    bootstrap_conditional_ratio_draws,
    bootstrap_index_matrix,
    bootstrap_mean_draws,
    bootstrap_metrics,
    chunked_paired_score_gap_bootstrap,
    exact_binomial_ci,
    hierarchical_bootstrap_diff,
    holm,
    holm_fixed_width,
    nan_percentile_ci,
    paired_bootstrap,
    paired_metric_bootstrap,
    percentile_ci,
    score_row_arrays,
    seed_task_bootstrap_interval,
    shuffled_label_null_draws,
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


def test_holm_rejects_invalid_p_values():
    with pytest.raises(ValueError, match="invalid p-value"):
        holm({"a": float("nan")})
    with pytest.raises(ValueError, match="invalid p-value"):
        holm({"a": -0.1})
    with pytest.raises(ValueError, match="invalid p-value"):
        holm({"a": 1.1})
    assert holm({}) == {}


def test_holm_fixed_width_rejects_incoherent_width():
    with pytest.raises(ValueError, match="fixed Holm width"):
        holm_fixed_width({"a": 0.1, "b": 0.2}, 1)


def test_two_level_bootstrap_fails_closed_on_degenerate_input():
    with pytest.raises(ValueError, match="positive integer"):
        two_level_bootstrap(np.ones((1, 1)), np.ones(1), resamples=0)
    with pytest.raises(ValueError, match="at least one seed"):
        two_level_bootstrap(np.empty((0, 1)), np.ones(1), resamples=2)
    with pytest.raises(ValueError, match="at least one seed"):
        two_level_bootstrap(np.empty((1, 0)), np.ones(0), resamples=2)
    with pytest.raises(ValueError, match="finite"):
        two_level_bootstrap(np.array([[float("nan")]]), np.ones(1), resamples=2)


def test_percentile_interval_validation_and_nan_variant():
    with pytest.raises(ValueError, match="finite draws"):
        percentile_ci([0.0, float("nan")])
    with pytest.raises(ValueError, match="non-empty"):
        percentile_ci([])
    lo, hi = nan_percentile_ci([0.0, float("nan"), 1.0])
    assert (lo, hi) == (0.025, 0.975)


def test_chunked_gap_bootstrap_preserves_exact_chunked_stream():
    ca = np.array([1.0, 0.0, 0.5])
    ta = np.ones(3)
    va = np.array([1.0, 0.0, 1.0])
    cb = np.array([0.0, 0.0, 0.5])
    tb = np.ones(3)
    vb = np.array([0.0, 0.0, 1.0])
    got_sw, got_vd = chunked_paired_score_gap_bootstrap(ca, ta, va, cb, tb, vb, resamples=7, seed=11, chunk_size=3)
    rng = np.random.default_rng(11)
    want_sw = np.empty(7)
    want_vd = np.empty(7)
    for lo in range(0, 7, 3):
        idx = rng.integers(0, 3, (min(3, 7 - lo), 3))
        want_sw[lo:lo + len(idx)] = ca[idx].sum(1) / ta[idx].sum(1) - cb[idx].sum(1) / tb[idx].sum(1)
        want_vd[lo:lo + len(idx)] = va[idx].mean(1) - vb[idx].mean(1)
    np.testing.assert_array_equal(got_sw, want_sw)
    np.testing.assert_array_equal(got_vd, want_vd)


def test_priced_bootstrap_primitives_exact_draw_semantics():
    idx = bootstrap_index_matrix(3, 5, 11)
    expected = np.random.default_rng(11).integers(0, 3, size=(5, 3))
    np.testing.assert_array_equal(idx, expected)
    values = np.array([1.0, 2.0, 4.0])
    np.testing.assert_array_equal(bootstrap_mean_draws(values, idx), values[idx].mean(axis=1))
    num = np.array([1.0, 0.0, 1.0])
    den = np.array([1.0, 0.0, 1.0])
    vals = bootstrap_conditional_ratio_draws(num, den, idx)
    vals_num = num[idx].mean(axis=1)
    vals_den = den[idx].mean(axis=1)
    expected_ratio = np.divide(vals_num, vals_den, out=np.full(5, np.nan), where=vals_den > 0)
    np.testing.assert_array_equal(vals, expected_ratio)


def test_shuffled_label_null_preserves_python_random_stream():
    import random

    labels = [0, 1, 0, 1, 1]
    def statistic(ys):
        return float(sum(ys))

    got = shuffled_label_null_draws(labels, statistic, permutations=6, seed=11)
    rng = random.Random(11)
    want = []
    for _ in range(6):
        shuffled = labels[:]
        rng.shuffle(shuffled)
        want.append(float(sum(shuffled)))
    assert got == want


def test_resampling_helpers_fail_closed_on_invalid_counts_and_shapes():
    with pytest.raises(ValueError, match="positive integer"):
        vectorized_row_bootstrap(rows(), None, resamples=0, seed=11)
    with pytest.raises(ValueError, match="aligned"):
        vectorized_row_bootstrap(rows(), rows()[:1], resamples=2, seed=11)
    with pytest.raises(ValueError, match="positive integer"):
        paired_bootstrap(np.ones(2), np.ones(2), resamples=0)
    with pytest.raises(ValueError, match="aligned"):
        paired_bootstrap(np.ones(0), np.ones(0), resamples=2)
    with pytest.raises(ValueError, match="positive integer"):
        seed_task_bootstrap_interval(lambda a, b, r: 0.0, 0, 1, np.random.default_rng(11), resamples=2)
    with pytest.raises(ValueError, match="positive integer"):
        seed_task_bootstrap_interval(lambda a, b, r: 0.0, 1, 1, np.random.default_rng(11), resamples=0)


def test_exact_binomial_ci_rejects_invalid_levels_and_counts_fail_closed():
    for level in (0.0, 1.0, -0.5, 1.5, float("nan"), float("inf"), float("-inf"), True, "0.95", 10**10000):
        with pytest.raises(ValueError, match="interval level"):
            exact_binomial_ci(0, 2, level=level)
    for k, n in ((3, 2), (-1, 2), (0, 0), (0, -1), (1.0, 2), (1, 2.0), (True, 2), (1, True)):
        with pytest.raises(ValueError, match="binomial counts"):
            exact_binomial_ci(k, n)


def test_exact_binomial_ci_valid_golden_values_and_boundary_controls():
    assert exact_binomial_ci(0, 2) == [0.0, 0.8419]
    assert exact_binomial_ci(1, 2) == [0.0126, 0.9874]
    assert exact_binomial_ci(5, 10) == [0.1871, 0.8129]
    assert exact_binomial_ci(np.int64(1), np.int64(3)) == [0.0084, 0.9057]
    assert exact_binomial_ci(1, 3, level=1e-12) == [0.2063, 0.5]
    assert exact_binomial_ci(1, 3, level=1 - 1e-12) == [0.0, 1.0]


def test_bootstrap_index_matrix_helpers_reject_invalid_indices_fail_closed():
    values = [1.0, 2.0, 3.0]
    num = [1.0, 0.0, 1.0]
    den = [1.0, 0.0, 1.0]
    exact_negative = np.array([[-1, -1, -1]])
    with pytest.raises(ValueError, match="within the resampled population"):
        bootstrap_mean_draws(values, exact_negative)
    with pytest.raises(ValueError, match="within the resampled population"):
        bootstrap_conditional_ratio_draws(num, den, exact_negative)
    bad_matrices = (
        np.array([[3, 0, 0]]),  # out of range
        np.array([[0.0, 1.0, 2.0]]),  # noninteger dtype, even though integer-valued
        np.array([[True, False, True]]),
        np.array([0, 1, 2]),  # not a matrix
        np.array([[0, 1]]),  # wrong resample width
        np.empty((0, 3), dtype=int),
        np.empty((1, 0), dtype=int),
        np.array([[0, 1, "2"]], dtype=object),
    )
    for bad in bad_matrices:
        with pytest.raises(ValueError, match="bootstrap indices"):
            bootstrap_mean_draws(values, bad)
        with pytest.raises(ValueError, match="bootstrap indices"):
            bootstrap_conditional_ratio_draws(num, den, bad)


def test_bootstrap_index_matrix_helpers_valid_golden_values_unchanged():
    idx = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int64)
    np.testing.assert_array_equal(
        bootstrap_mean_draws([1.0, 2.0, 4.0], idx),
        np.array([2.3333333333333335, 2.3333333333333335]),
    )
    np.testing.assert_array_equal(
        bootstrap_conditional_ratio_draws([1.0, 0.0, 1.0], [1.0, 1.0, 0.0], idx),
        np.array([1.0, 1.0]),
    )
    # Array-like integer matrices remain valid; validation must not consume or
    # mutate the pre-drawn matrix.
    idx_list = [[0, 1, 2], [2, 1, 0]]
    before = [row[:] for row in idx_list]
    np.testing.assert_array_equal(bootstrap_mean_draws([1.0, 2.0, 4.0], idx_list), np.array([2.3333333333333335] * 2))
    assert idx_list == before


def test_nan_percentile_ci_rejects_infinities_but_preserves_nan_draw_semantics():
    assert nan_percentile_ci([0.0, float("nan"), 1.0]) == (0.025, 0.975)
    for draws in (
        [0.0, float("nan"), float("inf"), 1.0],
        [0.0, float("-inf"), 1.0],
        [float("inf"), float("nan")],
    ):
        with pytest.raises(ValueError, match="infinite draws"):
            nan_percentile_ci(draws)
    for level in (0.0, 1.0, -0.5, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="interval level"):
            nan_percentile_ci([0.0, float("nan"), 1.0], level=level)
