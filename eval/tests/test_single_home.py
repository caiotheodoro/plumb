from __future__ import annotations

import inspect


def test_eval_modules_import_shared_stats():
    import plumb_forge.stats as stats

    import plumb_eval.gap as gap
    import plumb_eval.lmrow as lmrow
    import plumb_eval.trained as trained

    assert gap.row_arrays is stats.score_row_arrays
    assert lmrow.vectorized_row_bootstrap is stats.vectorized_row_bootstrap
    assert trained.seed_task_bootstrap_interval is stats.seed_task_bootstrap_interval
    assert inspect.getsource(stats.paired_metric_bootstrap)
