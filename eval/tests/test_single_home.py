from __future__ import annotations

import inspect

import numpy as np


def test_eval_modules_import_shared_stats():
    import plumb_forge.stats as stats

    import plumb_eval.cuetwin as cuetwin
    import plumb_eval.gap as gap
    import plumb_eval.lmrow as lmrow
    import plumb_eval.trained as trained

    assert gap.row_arrays is stats.score_row_arrays
    assert lmrow.vectorized_row_bootstrap is stats.vectorized_row_bootstrap
    assert trained.seed_task_bootstrap_interval is stats.seed_task_bootstrap_interval
    assert trained.bootstrap_rng is stats.bootstrap_rng
    assert gap.chunked_paired_score_gap_bootstrap is stats.chunked_paired_score_gap_bootstrap
    assert lmrow.exact_binomial_ci is stats.exact_binomial_ci
    assert lmrow.rounded_percentile_ci is stats.rounded_percentile_ci
    assert cuetwin.shuffled_label_null_draws is stats.shuffled_label_null_draws
    assert inspect.getsource(stats.paired_metric_bootstrap)


def test_lm_row_bootstrap_binds_shared_algorithm_without_changing_draws():
    import plumb_forge.stats as stats

    import plumb_eval.gap as gap
    import plumb_eval.lmrow as lmrow

    rows = [
        {"caught": 1.0, "total": 1.0, "parsed": 1.0, "emitted": 1.0},
        {"caught": 0.0, "total": 1.0, "parsed": 1.0, "emitted": 0.0},
        {"caught": 0.5, "total": 1.0, "parsed": 1.0, "emitted": 1.0},
    ]
    expected = stats.vectorized_row_bootstrap(
        rows, None, resamples=gap.RESAMPLES, seed=gap.BOOT_SEED)
    got = lmrow.row_bootstrap(rows, None)
    for want, have in zip(expected, got, strict=True):
        np.testing.assert_array_equal(want, have)
