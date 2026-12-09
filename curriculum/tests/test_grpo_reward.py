"""Proposer GRPO reward: V*D*N over parsed completions."""

from __future__ import annotations

import json

import pytest

from plumb_curriculum.buffer import TaskBuffer
from plumb_curriculum.grpo_reward import proposal_reward, score_completions
from plumb_curriculum.schema import Proposal

MATH_PROPOSAL = {
    "seed": 5, "n_lines": 6, "n_decoy": 1, "n_exceptions": 1,
    "injections": ["MATH_ERROR"], "difficulty": 0.5, "state": "CA",
    "rationale": "test",
}


def _json(proposal: dict) -> str:
    return json.dumps(proposal)


def test_valid_proposal_gets_positive_reward():
    p = Proposal.model_validate(MATH_PROPOSAL)
    r, rec = proposal_reward(p, TaskBuffer(), policy="linear", rollouts=8, seed=1)
    assert r > 0
    assert rec is not None and rec.valid


def test_unparseable_proposal_zero():
    r, rec = proposal_reward(None, TaskBuffer(), seed=1)
    assert r == 0.0 and rec is None


def test_invalid_proposal_zero():
    # DOUBLE_COUNT + TOTAL_MISMATCH may not co-render -> render can reject
    # after 12 tries; use an inconsistent one that fails validation instead.
    from plumb_curriculum.proposer import parse_proposal
    bad = parse_proposal('{"seed": 6, "n_exceptions": 2, "injections": ["MATH_ERROR"]}')
    assert bad is None  # validation rejects (count != len(injections))
    r, rec = proposal_reward(bad, TaskBuffer(), seed=1)
    assert r == 0.0 and rec is None


def test_score_completions_group():
    texts = [_json(MATH_PROPOSAL), "garbage not json"]
    rewards, records = score_completions(texts, TaskBuffer(), seeds=[1, 2])
    assert len(rewards) == 2
    assert rewards[0] > 0 and rewards[1] == 0.0
    assert records[0] is not None and records[1] is None


def test_novelty_within_group():
    """Two identical valid proposals in one group: the second is not novel
    because the first was added to the buffer."""
    texts = [_json(MATH_PROPOSAL), _json(MATH_PROPOSAL)]
    rewards, _ = score_completions(texts, TaskBuffer(), seeds=[10, 11])
    assert rewards[0] > rewards[1]
    assert rewards[1] == 0.0  # hard-zeroed by the buffer


def test_reward_deterministic():
    a, _ = score_completions([_json(MATH_PROPOSAL)], TaskBuffer(), seeds=[7])
    b, _ = score_completions([_json(MATH_PROPOSAL)], TaskBuffer(), seeds=[7])
    assert a == pytest.approx(b)
