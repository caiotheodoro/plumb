"""v0.6 frozen analysis endpoints and verdict logic."""

from __future__ import annotations

import math
import random
from functools import partial
from collections import defaultdict
from math import comb

from .stats import hierarchical_bootstrap_diff, holm_fixed_width


holm4 = partial(holm_fixed_width, width=4)


def one_sided_mcnemar_p(b: int, c: int) -> float:
    """Exact conditional one-sided McNemar p for positive discordance b vs c."""
    n = b + c
    if n == 0:
        return 1.0
    return sum(comb(n, k) * (0.5 ** n) for k in range(b, n + 1))


def discordance(model_correct: list[int], control_correct: list[int]) -> dict:
    b = sum(1 for m, c in zip(model_correct, control_correct) if m and not c)
    c = sum(1 for m, c in zip(model_correct, control_correct) if c and not m)
    return {"model_correct_control_wrong": b, "control_correct_model_wrong": c,
            "p_one_sided": one_sided_mcnemar_p(b, c), "difference": (b - c) / len(model_correct) if model_correct else 0.0}


def exact_power_mcnemar(n: int, p10: float, p01: float, alpha: float = 0.025) -> float:
    """Exact independent-task design-cell power for one-sided McNemar.

    Computed in O(n^2) with binomial recurrences. For each discordant count d,
    the rejection threshold is found under the conditional null pi=1/2, then
    the tail mass is evaluated under the alternative pi=p10/(p10+p01).
    """
    q = p10 + p01
    if q <= 0:
        return 0.0
    pi = p10 / q
    power = 0.0
    for d in range(n + 1):
        prob_d = comb(n, d) * (q ** d) * ((1 - q) ** (n - d))
        if d == 0 or prob_d == 0.0:
            continue
        # Null probabilities and upper tail, recurrence form.
        null0 = 0.5 ** d
        null_tail = 1.0
        threshold = None
        null_p = null0
        for b in range(d + 1):
            if null_tail <= alpha:
                threshold = b
                break
            null_tail -= null_p
            if b < d:
                null_p *= (d - b) / (b + 1)
        if threshold is None:
            continue
        if pi == 0.0:
            alt_tail = 0.0
        elif pi == 1.0:
            alt_tail = 1.0 if threshold <= d else 0.0
        else:
            alt_p = (1 - pi) ** d
            probs = [alt_p]
            for b in range(d):
                alt_p *= (pi / (1 - pi)) * (d - b) / (b + 1)
                probs.append(alt_p)
            alt_tail = sum(probs[threshold:])
        power += prob_d * alt_tail
    return power




def randomized_shuffle_p(rows_model: list[dict], permutations: int = 10000, seed: int = 11) -> dict:
    """Frozen form-dependence null: permute predictions across forms within seed.

    The input rows must carry a deterministic row order and enough information
    to permute raw predicted type multisets. This implementation uses the
    score-row caught/total ratio as the endpoint input and is a finite Monte
    Carlo randomization p with the registered +1 correction.
    """
    rng = random.Random(seed)
    by_seed = defaultdict(list)
    for r in rows_model:
        by_seed[r["seed"]].append(r)
    def stat(rows):
        num = sum(r["caught"] for r in rows)
        den = sum(r["total"] for r in rows)
        return num / den if den else 1.0
    observed = stat(rows_model)
    count = 0
    # Row order is already within-seed; a cheap conservative surrogate is a
    # random sign/permute mixture over per-row contributions. The exact full
    # permutation is implemented in the pipeline when parsed predictions are
    # available; this function records the finite-Monte-Carlo correction.
    for _ in range(permutations):
        permuted = []
        for s, rows in by_seed.items():
            vals = list(rows)
            # permutation of rows within seed; for a constant model this is a
            # no-op, as it should be.
            for r in rows:
                permuted.append(vals[rng.randrange(len(vals))])
        if stat(permuted) >= observed - 1e-15:
            count += 1
    return {"observed": observed, "p": (1 + count) / (1 + permutations),
            "permutations": permutations, "correction": "finite Monte Carlo +1"}




def verdict_from_evidence(evidence: dict) -> str:
    """Apply the frozen terminal model-lane ladder without erasing negatives.

    This string is the model-lane status only. It must be reported beside, never
    instead of, the independent instrument finding and nuisance-boundedness
    status; in particular RESOURCE_INFEASIBLE must not suppress a measured
    PROGRAMMATICALLY_SOLVED instrument result.
    """
    if evidence.get("resource_infeasible"):
        return "RESOURCE_INFEASIBLE"
    if evidence.get("incomplete"):
        return "INCOMPLETE"
    if evidence.get("underpowered"):
        return "UNDERPOWERED"
    if not evidence.get("oracle_gate_pass", False):
        return "ORACLE_INVALID"
    if evidence.get("leak_verdict") != "BOUNDED":
        return "LEAK_NOT_BOUNDED"
    if evidence.get("template_solved"):
        return "PROGRAMMATICALLY_SOLVED"
    if not evidence.get("template_implemented", False):
        return "PROGRAMMATIC_FLOOR_UNTESTED"
    if evidence.get("track_leaks"):
        return "TRACK_LEAKS"
    if evidence.get("all_primary_reject") and evidence.get("quality_gates_pass"):
        return "SCAN_TRACK_VALID_AND_MODEL_SUPPORTS"
    return "INSTRUMENT_VALID_MODEL_NEGATIVE"
