"""Bootstrap, resampling, interval, and multiplicity helpers.

This module is the single home for maintained implementations. The functions
deliberately preserve the different historical RNG-consumption orders that
produced committed artifacts; consolidating the home of an algorithm is not
licence to alter a measurement byte. The distinct artifact algorithms are
intentionally narrow and named: Python-random row bootstraps for
curriculum/Path A, numpy-vectorized row bootstraps for LM rows, chunked paired
score-row bootstraps for shortcut gaps, seed/task loops for the trained
baseline, two-level numpy resampling for v0.7, mean/conditional-ratio
resampling for priced rows, answer-permutation nulls, shuffled-label threshold
nulls, exact binomial intervals, and the frozen v0.6 hierarchical bootstrap.

Frozen terminal-evidence exceptions are explicit rather than hidden: immutable
or byte-pinned v0.6 legacy code retains `randomized_shuffle_p` and the copied
`_permute_predictions_within_seed` form-dependence permutation bodies. Those
are frozen evidence compatibility surfaces, not new duplicated engineering
implementations, and they are not edited cosmetically.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .score import summarize, verdict_correct

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 11


def _validate_pvalues(pvalues: dict[str, float]) -> None:
    # An empty family is a valid no-comparison result in small harness smoke
    # frames; the values themselves must still be well-formed when present.
    for name, value in pvalues.items():
        x = float(value)
        if not np.isfinite(x) or x < 0.0 or x > 1.0:
            raise ValueError(f"invalid p-value for {name}: {value!r}")


def _validate_resamples(resamples: int) -> None:
    if not isinstance(resamples, int) or resamples <= 0:
        raise ValueError("resamples must be a positive integer")


def _validate_interval_level(level: float) -> float:
    """Return a finite interval level, rejecting accidental coercions fail-closed."""
    if isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, float, np.integer, np.floating)):
        raise ValueError("interval level must be a finite number strictly between zero and one")
    try:
        value = float(level)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("interval level must be a finite number strictly between zero and one") from exc
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("interval level must be a finite number strictly between zero and one")
    return value


def _validate_binomial_counts(k: int, n: int) -> tuple[int, int]:
    """Validate exact integer Clopper-Pearson trial counts before arithmetic."""
    if (
        isinstance(k, (bool, np.bool_))
        or isinstance(n, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or not isinstance(n, (int, np.integer))
    ):
        raise ValueError("binomial counts must be integer values")
    kk, nn = int(k), int(n)
    if nn <= 0 or kk < 0 or kk > nn:
        raise ValueError("binomial counts must satisfy integer 0 <= k <= n with n positive")
    return kk, nn


def _validate_bootstrap_indices(indices: np.ndarray, population_size: int) -> np.ndarray:
    """Validate a two-dimensional integer bootstrap index matrix without mutation."""
    try:
        idx = np.asarray(indices)
    except (TypeError, ValueError) as exc:
        raise ValueError("bootstrap indices must be a two-dimensional integer matrix") from exc
    if idx.ndim != 2 or idx.shape[0] == 0 or idx.shape[1] == 0:
        raise ValueError("bootstrap indices must be a non-empty two-dimensional matrix")
    if idx.shape[1] != population_size:
        raise ValueError("bootstrap indices must resample the full population width")
    if not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("bootstrap indices must have an integer dtype")
    if np.any(idx < 0) or np.any(idx >= population_size):
        raise ValueError("bootstrap indices must be within the resampled population")
    return idx


def holm(pvalues: dict[str, float], *, digits: int | None = None) -> dict[str, float]:
    """Holm step-down adjusted p-values for a family of comparisons."""
    _validate_pvalues(pvalues)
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
    _validate_pvalues(pvalues)
    if not isinstance(width, int) or width < len(pvalues) or width <= 0:
        raise ValueError("fixed Holm width must be a positive integer at least the family size")
    items = sorted(pvalues.items(), key=lambda z: z[1])
    out = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, (width - rank) * p)
        running = max(running, val)
        out[name] = running
    return out


def percentile_ci(draws: Sequence[float] | np.ndarray, level: float = 0.95) -> tuple[float, float]:
    arr = np.asarray(draws, dtype=float)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("percentile interval needs non-empty finite draws")
    level = _validate_interval_level(level)
    # Evaluate the two quantiles as scalar calls and in a form that makes the
    # frozen 95% quantiles exactly 2.5 and 97.5. This preserves the final-bit
    # floating-point bytes of the legacy call sites.
    lo = np.percentile(arr, 50 - level * 50)
    hi = np.percentile(arr, 50 + level * 50)
    return float(lo), float(hi)


def nan_percentile_ci(draws: Sequence[float] | np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval that ignores NaN resamples with undefined conditioning sets.

    NaN is the only tolerated nonfinite value: it marks a resample whose
    conditioning set was undefined.  Infinite values are measurement arithmetic,
    not missingness, and are rejected before percentile interpolation can turn
    them into an incoherent or warning-dependent interval.
    """
    arr = np.asarray(draws, dtype=float)
    if arr.size == 0:
        raise ValueError("percentile interval needs at least one finite draw")
    if np.any(np.isinf(arr)):
        raise ValueError("nan-tolerant percentile interval rejects infinite draws")
    if not np.any(np.isfinite(arr)):
        raise ValueError("percentile interval needs at least one finite draw")
    level = _validate_interval_level(level)
    # Scalar calls and exact 2.5/97.5 construction preserve the legacy
    # conditional-ratio artifact bytes for the same final-bit reason.
    lo = np.nanpercentile(arr, 50 - level * 50)
    hi = np.nanpercentile(arr, 50 + level * 50)
    return float(lo), float(hi)


def rounded_percentile_ci(draws: Sequence[float] | np.ndarray, digits: int = 4) -> list[float]:
    """Rounded two-sided percentile interval in the exact artifact list form."""
    lo, hi = percentile_ci(draws)
    return [round(lo, digits), round(hi, digits)]


def bootstrap_index_matrix(n: int, resamples: int, seed: int) -> np.ndarray:
    """One numpy matrix of task indices; the priced artifacts consume this exact stream."""
    if not isinstance(n, int) or n <= 0:
        raise ValueError("bootstrap population size must be a positive integer")
    _validate_resamples(resamples)
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def bootstrap_mean_draws(values: Sequence[float], indices: np.ndarray) -> np.ndarray:
    """Resampled column-mean draws for a pre-drawn bootstrap index matrix."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("mean bootstrap values must be a non-empty finite vector")
    idx = _validate_bootstrap_indices(indices, len(arr))
    return arr[idx].mean(axis=1)


def bootstrap_conditional_ratio_draws(num: Sequence[float], den: Sequence[float], indices: np.ndarray) -> np.ndarray:
    """Ratio-of-resampled-means draws; undefined zero-denominator draws stay NaN."""
    num_arr = np.asarray(num, dtype=float)
    den_arr = np.asarray(den, dtype=float)
    if num_arr.ndim != 1 or den_arr.ndim != 1 or num_arr.shape != den_arr.shape or num_arr.size == 0:
        raise ValueError("conditional bootstrap arrays must be non-empty aligned finite vectors")
    if not np.all(np.isfinite(num_arr)) or not np.all(np.isfinite(den_arr)):
        raise ValueError("conditional bootstrap arrays must be finite")
    idx = _validate_bootstrap_indices(indices, len(num_arr))
    vals_num = num_arr[idx].mean(axis=1)
    vals_den = den_arr[idx].mean(axis=1)
    return np.divide(vals_num, vals_den, out=np.full(len(idx), np.nan), where=vals_den > 0)


def chunked_paired_score_gap_bootstrap(
    ca: np.ndarray,
    ta: np.ndarray,
    va: np.ndarray,
    cb: np.ndarray,
    tb: np.ndarray,
    vb: np.ndarray,
    *,
    resamples: int,
    seed: int,
    chunk_size: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact chunked paired numpy bootstrap used by shortcut-gap artifacts."""
    n = len(ca)
    if n == 0 or not (len(ta) == len(va) == len(cb) == len(tb) == len(vb) == n):
        raise ValueError("paired score arrays must be non-empty and aligned")
    _validate_resamples(resamples)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    rng = np.random.default_rng(seed)
    sw = np.empty(resamples)
    vd = np.empty(resamples)
    for lo in range(0, resamples, chunk_size):
        idx = rng.integers(0, n, (min(chunk_size, resamples - lo), n))
        sw[lo:lo + len(idx)] = (ca[idx].sum(1) / ta[idx].sum(1)
                                - cb[idx].sum(1) / tb[idx].sum(1))
        vd[lo:lo + len(idx)] = va[idx].mean(1) - vb[idx].mean(1)
    return sw, vd


def exact_binomial_ci(k: int, n: int, level: float = 0.95) -> list[float]:
    """Clopper-Pearson interval for k successes in n trials, by bisection
    on the binomial tail. A percentile bootstrap of an all-zero column is
    [0, 0] and says nothing; this is the bound to read when k is 0."""
    k, n = _validate_binomial_counts(k, n)
    level = _validate_interval_level(level)
    a = (1 - level) / 2

    def tail_ge(p):  # P(X >= k)
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i)
                   for i in range(k, n + 1))

    def solve(f, target):  # f increasing in p
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(tail_ge, a)
    high = 1.0 if k == n else solve(
        lambda p: tail_ge(p) - math.comb(n, k) * p ** k * (1 - p) ** (n - k),
        1 - a)
    return [round(low, 4), round(high, 4)]


def bootstrap_rng(seed: int):
    """The single numpy generator construction used for artifact bootstrap streams."""
    return np.random.default_rng(seed)


def permutation_null_draws(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], tuple[float, float]],
    *,
    permutations: int,
    seed: int,
) -> np.ndarray:
    """Exact permutation-null draw loop used by the answer-independence control."""
    _validate_resamples(permutations)
    arr = np.asarray(values)
    if arr.size == 0:
        raise ValueError("permutation null needs a non-empty assignment vector")
    rng = bootstrap_rng(seed)
    out = np.empty((permutations, 2))
    for k in range(permutations):
        out[k] = statistic(rng.permutation(arr))
    return out


def shuffled_label_null_draws(
    labels: Sequence,
    statistic: Callable[[list], float],
    *,
    permutations: int,
    seed: int,
) -> list[float]:
    """Exact Python-random shuffled-label null loop used by the cue-threshold control."""
    _validate_resamples(permutations)
    if not labels:
        raise ValueError("shuffled-label null needs labels")
    rng = random.Random(seed)
    null = []
    for _ in range(permutations):
        shuffled = list(labels)
        rng.shuffle(shuffled)
        null.append(statistic(shuffled))
    return null


def paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    stat: Callable[[np.ndarray], float] = np.mean,
) -> np.ndarray:
    """Paired percentile-bootstrap draws of ``stat(a) - stat(b)``."""
    _validate_resamples(resamples)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("paired bootstrap needs non-empty aligned arrays")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("paired bootstrap arrays must be finite")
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
    _validate_resamples(resamples)
    if cells.ndim != 2 or cells.shape[1] != len(floor):
        raise ValueError("cells must have shape (n_seeds, n_tasks) matching floor")
    if cells.shape[0] == 0 or cells.shape[1] == 0:
        raise ValueError("two-level bootstrap needs at least one seed and one task")
    if not np.all(np.isfinite(cells)) or not np.all(np.isfinite(floor)):
        raise ValueError("two-level bootstrap inputs must be finite")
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
    _validate_resamples(resamples)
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
    _validate_resamples(resamples)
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
    _validate_resamples(resamples)
    ca, ta, va = score_row_arrays(rows_a)
    n = len(ca)
    if n == 0 or (rows_b is not None and len(rows_b) != n):
        raise ValueError("row bootstrap needs non-empty aligned rows")
    if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(ta)) and np.all(np.isfinite(va))):
        raise ValueError("row bootstrap arrays must be finite")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))

    def sw(c: np.ndarray, t: np.ndarray) -> np.ndarray:
        den = t[idx].sum(1)
        return np.divide(c[idx].sum(1), den, out=np.ones(resamples), where=den > 0)

    a_sw, a_v = sw(ca, ta), va[idx].mean(1)
    if rows_b is None:
        return a_sw, a_v
    cb, tb, vb = score_row_arrays(rows_b)
    if not (np.all(np.isfinite(cb)) and np.all(np.isfinite(tb)) and np.all(np.isfinite(vb))):
        raise ValueError("row bootstrap arrays must be finite")
    return a_sw - sw(cb, tb), a_v - vb[idx].mean(1)


def seed_task_bootstrap_interval(fn: Callable, n_seeds: int, n_tasks: int, rng, resamples: int = DEFAULT_RESAMPLES) -> list[float]:
    """Exact loop used by the trained-baseline two-level intervals."""
    _validate_resamples(resamples)
    if not isinstance(n_seeds, int) or n_seeds <= 0 or not isinstance(n_tasks, int) or n_tasks <= 0:
        raise ValueError("seed/task bootstrap dimensions must be positive integers")
    out = np.empty(resamples)
    for b in range(resamples):
        out[b] = fn(
            rng.integers(0, n_seeds, n_seeds),
            rng.integers(0, n_tasks, n_tasks),
            rng,
        )
    return rounded_percentile_ci(out)


def hierarchical_bootstrap_diff(
    rows_model: list[dict],
    rows_control: list[dict],
    metric: str = "severity",
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Exact v0.6 seed-then-task hierarchical bootstrap implementation."""
    _validate_resamples(resamples)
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
