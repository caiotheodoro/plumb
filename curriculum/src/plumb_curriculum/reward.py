"""V * D * N curriculum reward (Ornith-1.5 blog), mapped onto plumb's assets.

    R_task(q, s, tau) = V(q, s) * D(q, s, tau) * N(q)

  V  validity/verifiability  -> plumb_forge.oracle_gate: is the injected set
       exactly what the oracle recomputes? (hard gate: V=0 => R=0)
  D  frontier difficulty     -> exp(-(p - p*)^2 / 2*sigma^2), p* = 0.2,
       p = observed success rate of the current policy's rollouts on the task
  N  novelty                 -> 1 - max similarity vs the task buffer
       (exact signature + MinHash near-dup)

Validity is a hard gate per the blog; the multiplicative formulation keeps the
proposer from trading validity for difficulty or novelty.
"""

from __future__ import annotations

import math
import random

from plumb_forge.generate import task as _task

from .buffer import TaskBuffer
from .schema import Proposal

DEFAULT_P_STAR = 0.2
DEFAULT_SIGMA = 0.2


def render(proposal: Proposal):
    """Render a proposal into a concrete Task, or None if the oracle gate
    rejects the proposed injection set (V = 0).

    Deterministic given proposal.seed: the generator rng is seeded from it.
    """
    rng = random.Random(proposal.seed)
    try:
        return _task(
            rng, proposal.seed, injections=proposal.injections,
            difficulty=proposal.difficulty, n_lines=proposal.n_lines,
            n_decoy=proposal.n_decoy,
            state=proposal.state or None,
        )
    except RuntimeError:
        return None


def validity_reward(task) -> float:
    """V: 1.0 iff the proposal realized into an oracle-gated Task, else 0.0."""
    return 1.0 if task is not None else 0.0


def frontier_reward(successes: int, n: int, p_star: float = DEFAULT_P_STAR,
                    sigma: float = DEFAULT_SIGMA) -> float:
    """D: exp(-(p - p*)^2 / 2*sigma^2) over the empirical rollout success rate."""
    if n <= 0:
        return 0.0
    p = successes / n
    return math.exp(-((p - p_star) ** 2) / (2 * sigma**2))


def novelty_reward(proposal: Proposal, task, buffer: TaskBuffer,
                   candidate: str = "legacy_max_type_content") -> float:
    """N under the selected R54 candidate; the default is the historical metric."""
    return buffer.novelty_candidate(proposal, task, candidate)


def task_reward(proposal: Proposal, task, successes: int, n: int, buffer: TaskBuffer,
                p_star: float = DEFAULT_P_STAR, sigma: float = DEFAULT_SIGMA,
                candidate: str = "legacy_max_type_content") -> float:
    """R_task = V * D * N. A failed render or a duplicate is hard-zeroed."""
    v = validity_reward(task)
    if v == 0.0:
        return 0.0
    d = frontier_reward(successes, n, p_star=p_star, sigma=sigma)
    nn = novelty_reward(proposal, task, buffer, candidate=candidate)
    return v * d * nn
