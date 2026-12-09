"""Bootstrap and multiplicity helpers. The only copies in the repo.

The functions in this module deliberately preserve the different historical
RNG-consumption orders that produced committed artifacts.  Consolidating the
home of an algorithm is not licence to alter a measurement byte.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .score import summarize, verdict_correct

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 11


def holm(pvalues: dict[str, float], *, digits: int | None = None) -> dict[str, float]:
    """Holm step-down adjusted p-values for a family of comparisons."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = round(running, digits) if digits is not None else running
    return out


def holm_fixed_width(pvalues: dict[str, float], width: int) -> dict[str, float]:
    """Holm using a fixed family width, even when fewer p-values are supplied.

    The v0.6 terminal family froze width four.  This is intentionally not the
    same function as generic `holm` when the input dictionary is incomplete.
    """
    items = sorted(pvalues.items(), key=lambda z: z[1])
    out = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, (width - rank) * p)
        running = max(running, val)
        out[name] = running
    return out


def percentile_ci(draws: Sequence[float], level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(draws, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    stat: Callable[[np.ndarray], float] = np.mean,
) -> np.ndarray:
    """Paired percentile-bootstrap draws of ``stat(a) - stat(b)``."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs aligned arrays")
    rng = np.random.default_rng(seed)
    n = len(a)
    out = np.empty(resamples)
    for j in range(resamples):
        idx = rng.integers(0, n, n)
        out[j] = stat(a[idx]) - stat(b[idx])
    return out


def two_level_bootstrap(
    cells: np.ndarray,
    floor: np.ndarray,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    """Resample model seeds, then tasks within each generator-seed stratum.

    ``cells`` has shape ``(n_seeds, n_tasks)`` and ``floor`` shape
    ``(n_tasks,)``.  If ``strata`` is omitted all tasks form one stratum.
    Draws are differences in mean task correctness from the floor.
    """
    cells = np.asarray(cells, dtype=float)
    floor = np.asarray(floor, dtype=float)
    if cells.ndim != 2 or cells.shape[1] != len(floor):
        raise ValueError("cells must have shape (n_seeds, n_tasks) matching floor")
    if strata is None:
        strata = np.zeros(len(floor), dtype=int)
    strata = np.asarray(strata)
    if len(strata) != len(floor):
        raise ValueError("strata length must match n_tasks")
    rng = np.random.default_rng(seed)
    n_seeds = cells.shape[0]
    out = np.empty(resamples)
    stratum_indices = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for r in range(resamples):
        seed_idx = rng.integers(0, n_seeds, n_seeds)
        total = count = 0.0
        for inds in stratum_indices:
            task_idx = rng.integers(0, len(inds), len(inds))
            chosen_tasks = inds[task_idx]
            diff = cells[seed_idx][:, chosen_tasks] - floor[chosen_tasks]
            total += float(diff.mean()) * len(inds)
            count += float(len(inds))
        out[r] = total / count if count else 0.0
    return out


def bootstrap_metrics(
    rows: list[dict],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    legacy_vacuous_precision: bool = False,
) -> dict:
    """Exact Python-random bootstrap historically used by curriculum intervals."""
    if not rows:
        raise ValueError("no score rows")
    point = summarize(rows, legacy_vacuous_precision)
    rng = random.Random(seed)
    n = len(rows)
    keys = (
        "parse_rate",
        "severity_weighted_recall",
        "high_recall",
        "precision",
        "corrected_figure_exact_match",
    )
    acc: dict[str, list[float | None]] = {k: [] for k in keys}
    for _ in range(resamples):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        s = summarize(sample, legacy_vacuous_precision)
        for k in keys:
            acc[k].append(s[k])
    out: dict[str, Any] = {"n": n, "resamples": resamples, "seed": seed}
    for k in keys:
        vals = sorted(v for v in acc[k] if v is not None)
        if not vals:
            out[k] = {"point": point[k], "ci95": [None, None], "n_defined_resamples": 0}
            continue
        lo = vals[int(0.025 * (len(vals) - 1))]
        hi = vals[int(0.975 * (len(vals) - 1))]
        out[k] = {"point": point[k], "ci95": [lo, hi]}
        if len(vals) != resamples:
            out[k]["n_defined_resamples"] = len(vals)
    return out


PAIRED_KEYS = (
    "severity_weighted_recall",
    "high_recall",
    "precision",
    "corrected_figure_exact_match",
    "verdict_accuracy",
)


def paired_metric_bootstrap(
    rows_a: list[dict],
    rows_b: list[dict],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    keys: tuple[str, ...] = PAIRED_KEYS,
    legacy_vacuous_precision: bool = False,
) -> dict:
    """Exact Python-random paired metric bootstrap used for Path A rows."""
    if len(rows_a) != len(rows_b):
        raise ValueError("paired bootstrap needs equal-length, aligned rows")
    if not rows_a:
        raise ValueError("no score rows")
    n = len(rows_a)
    pa = summarize(rows_a, legacy_vacuous_precision)
    pb = summarize(rows_b, legacy_vacuous_precision)
    rng = random.Random(seed)
    acc: dict[str, list[float | None]] = {k: [] for k in keys}
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = summarize([rows_a[i] for i in idx], legacy_vacuous_precision)
        sb = summarize([rows_b[i] for i in idx], legacy_vacuous_precision)
        for k in keys:
            va, vb = sa[k], sb[k]
            acc[k].append(None if va is None or vb is None else va - vb)
    out: dict[str, Any] = {
        "n": n,
        "resamples": resamples,
        "seed": seed,
        "unit": "benchmark task (paired); one training run per arm",
    }
    for k in keys:
        vals = sorted(v for v in acc[k] if v is not None)
        va, vb = pa[k], pb[k]
        diff = None if va is None or vb is None else va - vb
        if not vals:
            out[k] = {
                "diff": diff,
                "ci95": [None, None],
                "share_le_zero": None,
                "p_two_sided": None,
                "n_defined_resamples": 0,
            }
            continue
        le0 = sum(1 for v in vals if v <= 0) / len(vals)
        ge0 = sum(1 for v in vals if v >= 0) / len(vals)
        out[k] = {
            "diff": diff,
            "ci95": [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]],
            "share_le_zero": le0,
            "p_two_sided": max(1.0 / len(vals), min(1.0, 2 * min(le0, ge0))),
        }
        if len(vals) != resamples:
            out[k]["n_defined_resamples"] = len(vals)
    return out


def score_row_arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-task (caught weight, total weight, verdict correct) arrays."""
    c = np.array([r["caught"] for r in rows], float)
    t = np.array([r["total"] for r in rows], float)
    v = np.array(
        [float(bool(r["parsed"]) and (r["emitted"] > 0) == (r["total"] > 0)) for r in rows],
        float,
    )
    return c, t, v


def vectorized_row_bootstrap(
    rows_a: list[dict],
    rows_b: list[dict] | None,
    *,
    resamples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact numpy-vectorized LM-row bootstrap; preserves committed draws."""
    ca, ta, va = score_row_arrays(rows_a)
    n = len(ca)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))

    def sw(c: np.ndarray, t: np.ndarray) -> np.ndarray:
        den = t[idx].sum(1)
        return np.divide(c[idx].sum(1), den, out=np.ones(resamples), where=den > 0)

    a_sw, a_v = sw(ca, ta), va[idx].mean(1)
    if rows_b is None:
        return a_sw, a_v
    cb, tb, vb = score_row_arrays(rows_b)
    return a_sw - sw(cb, tb), a_v - vb[idx].mean(1)


def seed_task_bootstrap_interval(fn: Callable, n_seeds: int, n_tasks: int, rng, resamples: int = DEFAULT_RESAMPLES) -> list[float]:
    """Exact loop used by the trained-baseline two-level intervals."""
    out = np.empty(resamples)
    for b in range(resamples):
        out[b] = fn(
            rng.integers(0, n_seeds, n_seeds),
            rng.integers(0, n_tasks, n_tasks),
            rng,
        )
    return [
        round(float(np.percentile(out, 2.5)), 4),
        round(float(np.percentile(out, 97.5)), 4),
    ]


def hierarchical_bootstrap_diff(
    rows_model: list[dict],
    rows_control: list[dict],
    metric: str = "severity",
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Exact v0.6 seed-then-task hierarchical bootstrap implementation."""
    rng = random.Random(seed)
    by_seed_m = defaultdict(list)
    by_seed_c = defaultdict(list)
    for rm, rc in zip(rows_model, rows_control, strict=False):
        by_seed_m[rm["seed"]].append(rm)
        by_seed_c[rc["seed"]].append(rc)
    seeds = sorted(by_seed_m)
    vals = []

    def rowval(r):
        if metric == "severity":
            return r["caught"] / r["total"] if r["total"] else 1.0
        if metric == "verdict":
            return verdict_correct(r)
        if metric == "located":
            return r["located_caught"] / r["total"] if r["total"] else 1.0
        raise ValueError(metric)

    for _ in range(resamples):
        dm = dc = n = 0.0
        for s in (rng.choice(seeds) for _ in seeds):
            lm = by_seed_m[s]
            lc = by_seed_c[s]
            for _k in range(len(lm)):
                j = rng.randrange(len(lm))
                dm += rowval(lm[j])
                dc += rowval(lc[j])
                n += 1
        vals.append((dm - dc) / n if n else 0.0)
    vals.sort()
    return {
        "mean": sum(vals) / len(vals),
        "ci95": [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]],
        "resamples": resamples,
        "clustering": "seed then task hierarchical bootstrap",
    }
