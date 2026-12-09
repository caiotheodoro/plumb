from __future__ import annotations


def test_curriculum_intervals_are_shared_stats_reexports():
    import plumb_forge.stats as stats

    from plumb_curriculum import intervals

    assert intervals.bootstrap_metrics is stats.bootstrap_metrics
    assert intervals.paired_bootstrap is stats.paired_metric_bootstrap
    assert intervals.holm is stats.holm
