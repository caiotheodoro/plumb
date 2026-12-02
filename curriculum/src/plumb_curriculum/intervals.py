"""Bootstrap CIs over per-task score_predictions rows (hf-publication-specs §11.1).

Every reported metric gets a 95% bootstrap CI over tasks (10,000 resamples,
fixed seed). Point estimates without intervals do not ship.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from plumb_forge.score import summarize

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 11


def bootstrap_metrics(rows: list[dict], resamples: int = DEFAULT_RESAMPLES,
                      seed: int = DEFAULT_SEED) -> dict:
    if not rows:
        raise ValueError("no score rows")
    point = summarize(rows)
    rng = random.Random(seed)
    n = len(rows)
    keys = ("parse_rate", "severity_weighted_recall", "high_recall",
            "precision", "corrected_figure_exact_match")
    acc: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(resamples):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        s = summarize(sample)
        for k in keys:
            acc[k].append(s[k])
    out = {"n": n, "resamples": resamples, "seed": seed}
    for k in keys:
        vals = sorted(acc[k])
        lo = vals[int(0.025 * (resamples - 1))]
        hi = vals[int(0.975 * (resamples - 1))]
        out[k] = {"point": point[k], "ci95": [lo, hi]}
    return out


def intervals_from_eval_artifact(path: str | Path, resamples: int = DEFAULT_RESAMPLES,
                                 seed: int = DEFAULT_SEED) -> dict:
    art = json.loads(Path(path).read_text())
    rows = art.get("results_accum") or []
    out = bootstrap_metrics(rows, resamples=resamples, seed=seed)
    out["run"] = art.get("run")
    return out


PAIRED_KEYS = ("severity_weighted_recall", "high_recall", "precision",
               "corrected_figure_exact_match", "verdict_accuracy")


def paired_bootstrap(rows_a: list[dict], rows_b: list[dict],
                     resamples: int = DEFAULT_RESAMPLES,
                     seed: int = DEFAULT_SEED,
                     keys: tuple[str, ...] = PAIRED_KEYS) -> dict:
    """Paired bootstrap of metric(A) - metric(B) over tasks.

    `rows_a[i]` and `rows_b[i]` must score the SAME task. Each resample draws
    one set of task indices and applies it to both arms, so task difficulty
    cancels; comparing two unpaired intervals for overlap does not do that
    and is conservative for arms scored on the same tasks.

    The unit resampled is the benchmark task. Training-seed variance is NOT
    covered: each arm here is one training run.

    Returns per metric: the point difference, a 95% percentile interval, the
    share of resamples <= 0, and a two-sided bootstrap p (floored at
    1/resamples).
    """
    if len(rows_a) != len(rows_b):
        raise ValueError("paired bootstrap needs equal-length, aligned rows")
    if not rows_a:
        raise ValueError("no score rows")
    n = len(rows_a)
    pa, pb = summarize(rows_a), summarize(rows_b)
    rng = random.Random(seed)
    acc: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = summarize([rows_a[i] for i in idx])
        sb = summarize([rows_b[i] for i in idx])
        for k in keys:
            acc[k].append(sa[k] - sb[k])
    out: dict = {"n": n, "resamples": resamples, "seed": seed,
                 "unit": "benchmark task (paired); one training run per arm"}
    for k in keys:
        vals = sorted(acc[k])
        le0 = sum(1 for v in vals if v <= 0) / resamples
        ge0 = sum(1 for v in vals if v >= 0) / resamples
        out[k] = {
            "diff": pa[k] - pb[k],
            "ci95": [vals[int(0.025 * (resamples - 1))],
                     vals[int(0.975 * (resamples - 1))]],
            "share_le_zero": le0,
            "p_two_sided": max(1.0 / resamples, min(1.0, 2 * min(le0, ge0))),
        }
    return out


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values for a family of comparisons."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(order)
    out: dict[str, float] = {}
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out
