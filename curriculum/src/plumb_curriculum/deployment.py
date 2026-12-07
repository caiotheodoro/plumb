"""Deployment-anchored curriculum: mix constraint against a train/deployment prior.

Ornith's task reward is R = V * D * N. The study found that product is
distribution-blind: the loop drifted to a harder, shifted curriculum that
underperformed distribution-matched data. A fourth multiplicative term M does
not steer under accept-any-positive. The control that does:

    mix_feasible(buffer, proposal)  — hard reject if adding the proposal
                                      pushes the running mix past the prior
                                      (PASS/single/double + difficulty bins)

The prior is fitted on the *training* distribution (or a frozen deployment
profile derived from it). The held-out seed-777 benchmark is eval-only.
"""

from __future__ import annotations

import math
import random
from collections import Counter

from plumb_forge.schema import ExceptionType, Task

from .schema import Proposal

DIFF_BINS = ("easy", "mid", "hard")
BIN_RANGES = {"easy": (0.05, 0.39), "mid": (0.40, 0.69), "hard": (0.70, 0.95)}
DEFAULT_MIX_EPSILON = 0.08
# Running mix from n=1 is 0-or-100%. Do not enforce quotas until the buffer
# has enough tasks to estimate a 3-class mix.
DEFAULT_MIX_WARMUP = 6


def difficulty_bin(difficulty: float) -> str:
    if difficulty < 0.4:
        return "easy"
    if difficulty < 0.7:
        return "mid"
    return "hard"


class DeploymentProfile:
    """Marginals of the deployment/train distribution. Deterministic given tasks."""

    def __init__(self, tasks: list[Task]):
        diffs = [t.difficulty for t in tasks]
        self.n = len(tasks)
        self.difficulty_mean = (sum(diffs) / self.n) if self.n else 0.5
        self.difficulty_std = (
            (sum((d - self.difficulty_mean) ** 2 for d in diffs) / self.n) ** 0.5
            if self.n else 0.0
        )
        self.counts = Counter(len(t.expected.exceptions) for t in tasks)
        self.count_marginal = {k: v / self.n for k, v in self.counts.items()} if self.n else {}
        bins = Counter(difficulty_bin(d) for d in diffs)
        self.diff_bin_marginal = {b: bins.get(b, 0) / self.n for b in DIFF_BINS} if self.n else {
            b: 0.0 for b in DIFF_BINS
        }

    def difficulty_match(self, difficulty: float) -> float:
        if self.difficulty_std <= 0:
            return 1.0
        z = (difficulty - self.difficulty_mean) / self.difficulty_std
        return math.exp(-(z * z) / 2)

    def count_match(self, n_injections: int) -> float:
        """Target-marginal score: common deployment classes score higher."""
        return float(self.count_marginal.get(n_injections, 0.0))

    def match(self, proposal: Proposal) -> float:
        """Diagnostic scalar M = M_d * P(count). Not a control — use mix_feasible."""
        return self.difficulty_match(proposal.difficulty) * \
            self.count_match(len(proposal.injections))

    def mix_feasible(self, buffer, proposal: Proposal,
                     epsilon: float = DEFAULT_MIX_EPSILON,
                     warmup: int = DEFAULT_MIX_WARMUP) -> bool:
        """True iff adding proposal keeps running mix within epsilon of the prior.

        Empty buffer always accepts (need a first task). Until `warmup` tasks
        are in the buffer, mix is not estimated (a single accept would otherwise
        lock the over-represented class at 100%). After warmup, over-represented
        injection-counts and difficulty bins are rejected.
        """
        n = len(buffer)
        if n == 0 or n < warmup:
            return True
        k = len(proposal.injections)
        current_k = sum(1 for e in buffer.records() if len(e.proposal.injections) == k)
        if current_k / n >= self.count_marginal.get(k, 0.0) + epsilon:
            return False
        b = difficulty_bin(proposal.difficulty)
        current_b = sum(
            1 for e in buffer.records()
            if difficulty_bin(e.proposal.difficulty) == b)
        if current_b / n >= self.diff_bin_marginal.get(b, 0.0) + epsilon:
            return False
        return True

    def mix_hint(self, buffer, epsilon: float = DEFAULT_MIX_EPSILON,
                 warmup: int = DEFAULT_MIX_WARMUP) -> str:
        """Instruction naming currently feasible classes (under-represented)."""
        from plumb_forge.schema import ExceptionType
        labels = []
        probes = (
            (0, 0.25, "PASS (empty injections, n_exceptions=0, easy)"),
            (0, 0.55, "PASS (empty injections, mid difficulty)"),
            (1, 0.25, "single-injection easy"),
            (1, 0.55, "single-injection mid"),
            (1, 0.85, "single-injection hard"),
            (2, 0.25, "two-injection easy"),
            (2, 0.85, "two-injection hard"),
        )
        for k, d, label in probes:
            inj = [ExceptionType.MATH_ERROR] * k
            p = Proposal(seed=0, injections=inj, n_exceptions=k, difficulty=d)
            if self.mix_feasible(buffer, p, epsilon=epsilon, warmup=warmup):
                labels.append(label)
        if not labels:
            return ("Buffer mix is saturated. Propose PASS with empty injections "
                    "and easy difficulty (decimal integer seed, JSON only).")
        return ("Next proposal MUST be one of: " + "; ".join(labels)
                + ". seed must be a decimal integer. JSON only.")

    def deficit_proposal(self, buffer, seed: int,
                         epsilon: float = DEFAULT_MIX_EPSILON,
                         warmup: int = DEFAULT_MIX_WARMUP) -> Proposal | None:
        """Sample a proposal in an under-represented (count, bin) cell.

        Used when the LLM proposer mode-collapses onto an over-quota class.
        The mix constraint then *fills* the prior instead of silently rejecting.
        """
        cells: list[tuple[int, str]] = []
        for k in (0, 1, 2):
            for b, (lo, hi) in BIN_RANGES.items():
                inj = [ExceptionType.MATH_ERROR] * k
                probe = Proposal(seed=0, injections=inj, n_exceptions=k,
                                 difficulty=round((lo + hi) / 2, 2))
                if self.mix_feasible(buffer, probe, epsilon=epsilon, warmup=warmup):
                    cells.append((k, b))
        if not cells:
            return None
        rng = random.Random(seed)
        k, b = rng.choice(cells)
        lo, hi = BIN_RANGES[b]
        from plumb_forge.schema import HISTORICAL_EXCEPTION_TYPES
        types = list(HISTORICAL_EXCEPTION_TYPES)
        rng.shuffle(types)
        inj = types[:k]
        return Proposal(
            seed=seed % (2**31),
            n_lines=rng.randint(4, 8),
            n_decoy=rng.randint(0, 2),
            n_exceptions=k,
            injections=inj,
            difficulty=round(rng.uniform(lo, hi), 2),
            state=rng.choice(["DEFAULT", "CA", "TX", "WA"]),
            rationale="(mix deficit fill — controller, not proposer)",
        )

    @classmethod
    def from_jsonl(cls, path: str) -> "DeploymentProfile":
        tasks = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    tasks.append(Task.model_validate_json(line))
        return cls(tasks)

    from_benchmark_jsonl = from_jsonl  # back-compat alias; callers should use from_jsonl

    def describe(self) -> dict:
        return {
            "n": self.n,
            "difficulty_mean": round(self.difficulty_mean, 3),
            "difficulty_std": round(self.difficulty_std, 3),
            "count_marginal": {k: round(v, 3) for k, v in sorted(self.count_marginal.items())},
            "diff_bin_marginal": {k: round(v, 3) for k, v in self.diff_bin_marginal.items()},
        }
