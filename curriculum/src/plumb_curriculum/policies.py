"""Rollout policies used to estimate the frontier-difficulty term D.

The blog's D measures the *current policy's* success rate on a proposed task
(p* = 0.2 target). Until the object-level policy (27B RLVR) exists, the spike
uses placeholder policies. All are callables `p_success(task) -> float` giving
the probability a single rollout solves the task; the cli samples N rollouts
and counts successes against the oracle's expected verdict.

  perfect   p=1 on every task       -> D ~ 0 (nothing is on the frontier)
  coin      p=0.5 on every task     -> D ~ 0 at p*=0.2
  linear    p = clip(base*(1-d))    -> p crosses p* at d = 1 - p*/base;
             with base=1.0 the "frontier" sits at difficulty 0.8, which lets
             the D reward actually discriminate mid/high-difficulty tasks.
  oracle    p = 1 iff the policy predicts the exact expected verdict (mock
             agent with a per-type recall tuned by `quality`)
"""

from __future__ import annotations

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


def oracle_recall(quality: float = 0.6):
    """A mock agent that catches each expected exception with probability
    `quality` (independent per line) and never hallucinates. The task is
    'solved' iff every expected exception is caught."""
    def _p(task: Task) -> float:
        n = len(task.expected.exceptions)
        return quality ** n if n else 1.0
    return _p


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