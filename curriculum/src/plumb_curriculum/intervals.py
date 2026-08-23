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
