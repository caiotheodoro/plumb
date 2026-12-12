"""Proposer GRPO reward: R_task = V * D * N for one generated proposal.

This is the outcome reward the proposer policy is trained against. A proposal
is scored by parsing it to a Proposal, rendering it to an oracle-gated Task
(V), estimating frontier difficulty from policy rollouts (D, placeholder
policy until the object-level policy exists in P2), and novelty vs the task
buffer (N). Unparseable or invalid proposals get 0 (the proposer must learn to
emit valid, verifiable proposals first — V is a hard gate, per the blog).
"""

from __future__ import annotations

from . import policies
from .buffer import TaskBuffer
from .reward import frontier_reward, render, validity_reward
from .schema import CurriculumRecord, Proposal


def proposal_reward(proposal: Proposal | None, buffer: TaskBuffer,
                    policy: str = "linear", rollouts: int = 8,
                    seed: int = 0,
                    candidate: str = "legacy_max_type_content") -> tuple[float, CurriculumRecord | None]:
    """Score one proposal. Returns (R_task, record-or-None).

    record is None when the proposal is None or fails to render — the trainer
    still uses the 0 reward as the learning signal.
    """
    if proposal is None:
        return 0.0, None
    task = render(proposal)
    v = validity_reward(task)
    if v == 0.0 or task is None:
        return 0.0, None
    successes = policies.rollout_successes(task, policies.POLICIES[policy],
                                           rollouts, seed)
    d = frontier_reward(successes, rollouts)
    nn = buffer.novelty_candidate(proposal, task, candidate)
    r = v * d * nn
    if r > 0:
        from .buffer import BufferEntry
        buffer.add(BufferEntry(proposal=proposal, task=task))
    record = CurriculumRecord(
        proposal=proposal, valid=True, frontier=d, novelty=nn, reward=r,
        task_id=task.task_id, signature=task.signature,
        successes=successes, rollouts=rollouts)
    return r, record


def score_completions(completions: list[str], buffer: TaskBuffer,
                      seeds: list[int], policy: str = "linear",
                      rollouts: int = 8,
                      candidate: str = "legacy_max_type_content") -> tuple[list[float], list[CurriculumRecord | None]]:
    """Score a group of completions (one prompt). Returns (rewards, records)."""
    from .proposer import parse_proposal
    rewards: list[float] = []
    records: list[CurriculumRecord | None] = []
    for text, seed in zip(completions, seeds, strict=False):
        proposal = parse_proposal(text)
        r, rec = proposal_reward(proposal, buffer, policy=policy,
                                 rollouts=rollouts, seed=seed, candidate=candidate)
        rewards.append(r)
        records.append(rec)
    return rewards, records
