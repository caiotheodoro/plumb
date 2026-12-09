"""Bootstrap CIs over per-task score_predictions rows (hf-publication-specs §11.1).

Every reported metric gets a 95% bootstrap CI over tasks (10,000 resamples,
fixed seed). Point estimates without intervals do not ship.
"""

from __future__ import annotations

import json
from pathlib import Path

from plumb_forge import stats as _stats

bootstrap_metrics = _stats.bootstrap_metrics
holm = _stats.holm
paired_metric_bootstrap = _stats.paired_metric_bootstrap

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 11


def intervals_from_eval_artifact(path: str | Path, resamples: int = DEFAULT_RESAMPLES,
                                 seed: int = DEFAULT_SEED) -> dict:
    art = json.loads(Path(path).read_text())
    rows = art.get("results_accum") or []
    out = bootstrap_metrics(rows, resamples=resamples, seed=seed)
    out["run"] = art.get("run")
    return out


PAIRED_KEYS = ("severity_weighted_recall", "high_recall", "precision",
               "corrected_figure_exact_match", "verdict_accuracy")


paired_bootstrap = paired_metric_bootstrap
