"""Rollout policies used to estimate the frontier-difficulty term D.

The blog's D measures the *current policy's* success rate on a proposed task
(p* = 0.2 target). Placeholders (linear/coin/oracle) sit until a residual-error
profile from the object-level policy is loaded.

  perfect      p=1 on every task
  coin         p=0.5
  linear       p = clip(base*(1-d)); frontier at d = 1 - p*/base (~0.8 at base=1)
  linear-at    same, but frontier retargeted at a deployment-prior mean difficulty
  oracle       mock per-type recall
  error_profile empirical p from a JSON of residual-error rates (1.7B on train)
"""

from __future__ import annotations

import json
import os
import random

from plumb_forge.schema import Task, Verdict


def _clip(x: float, lo: float = 0.05, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def perfect(_: Task) -> float:
    return 1.0


def coin(_: Task) -> float:
    return 0.5


def linear(base: float = 1.0):
    def _p(task: Task) -> float:
        return _clip(base * (1.0 - task.difficulty))
    return _p


def linear_at(mean_difficulty: float, p_star: float = 0.2):
    """Retarget the linear frontier so p=p* at the deployment-prior mean difficulty."""
    denom = max(1e-6, 1.0 - mean_difficulty)
    base = p_star / denom
    return linear(base)


def oracle_recall(quality: float = 0.6):
    """A mock agent that catches each expected exception with probability
    `quality` (independent per line) and never hallucinates. The task is
    'solved' iff every expected exception is caught."""
    def _p(task: Task) -> float:
        n = len(task.expected.exceptions)
        return quality ** n if n else 1.0
    return _p


def error_profile(rates: dict):
    """p_success from empirical residual-error rates of an object-level policy.

    `rates` keys:
      by_count: {str(n_exceptions): p}
      default: fallback p
    """
    by_count = {int(k): float(v) for k, v in (rates.get("by_count") or {}).items()}
    default = float(rates.get("default", 0.5))

    def _p(task: Task) -> float:
        n = len(task.expected.exceptions)
        return _clip(by_count.get(n, default))
    return _p


def load_error_profile(path: str):
    with open(path) as f:
        return error_profile(json.load(f))


def resolve_policy(name: str, profile=None, error_profile_path: str | None = None):
    if error_profile_path:
        return load_error_profile(error_profile_path)
    if name in ("linear-at", "linear_at") and profile is not None:
        return linear_at(profile.difficulty_mean)
    if name in POLICIES:
        return POLICIES[name]
    if os.path.exists(name):
        return load_error_profile(name)
    raise KeyError(f"unknown policy {name!r}")


POLICIES = {
    "perfect": perfect,
    "coin": coin,
    "linear": linear(),
    "oracle": oracle_recall(),
}


def rollout_successes(task: Task, p_success, n: int, seed: int) -> int:
    """Sample n Bernoulli(rollouts) and count successes (deterministic on seed)."""
    rng = random.Random(seed)
    p = p_success(task)
    return sum(1 for _ in range(n) if rng.random() < p)
