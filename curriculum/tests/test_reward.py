"""Reward math: V hard-gates, D peaks at p*=0.2, N hard-zeros duplicates."""

from __future__ import annotations

import pytest

from plumb_forge.schema import ExceptionType

from plumb_curriculum.buffer import BufferEntry, TaskBuffer
from plumb_curriculum.reward import (
    DEFAULT_P_STAR,
    frontier_reward,
    novelty_reward,
    render,
    task_reward,
    validity_reward,
)
from plumb_curriculum.schema import Proposal


def test_frontier_peaks_at_p_star():
    best = frontier_reward(int(DEFAULT_P_STAR * 100), 100)
    assert best == pytest.approx(1.0, abs=1e-6)
    lo = frontier_reward(0, 100)
    hi = frontier_reward(100, 100)
    assert lo < best and hi < best
    # symmetric band about p*: p = 0.1 and p = 0.3 are equidistant from 0.2
    assert frontier_reward(10, 100) == pytest.approx(frontier_reward(30, 100))


def test_frontier_sigma_narrowing():
    tight = frontier_reward(0, 100, sigma=0.1)
    loose = frontier_reward(0, 100, sigma=0.4)
    assert tight < loose


def test_frontier_requires_positive_n():
    assert frontier_reward(0, 0) == 0.0


def test_render_produces_oracle_gated_task():
    p = Proposal(seed=42, injections=[ExceptionType.MATH_ERROR],
                 n_exceptions=1, difficulty=0.5)
    t = render(p)
    assert t is not None
    assert t.expected.verdict == "FLAG"
    assert ExceptionType.MATH_ERROR in {e.type for e in t.expected.exceptions}


def test_render_pass_task_valid():
    p = Proposal(seed=43, injections=[], n_exceptions=0, difficulty=0.4)
    t = render(p)
    assert t is not None
    assert t.expected.verdict == "PASS"
    assert validity_reward(t) == 1.0


def test_render_deterministic_on_seed():
    a = render(Proposal(seed=7, injections=[ExceptionType.RETAINAGE_ERROR], n_exceptions=1))
    b = render(Proposal(seed=7, injections=[ExceptionType.RETAINAGE_ERROR], n_exceptions=1))
    assert a is not None and b is not None
    assert a.signature == b.signature
    assert a.task_id == b.task_id


def test_validity_hard_gates_reward():
    p = Proposal(seed=44, injections=[ExceptionType.MATH_ERROR], n_exceptions=1)
    t = render(p)
    assert validity_reward(t) == 1.0
    assert task_reward(p, t, successes=2, n=8, buffer=TaskBuffer()) == \
        pytest.approx(frontier_reward(2, 8) * novelty_reward(p, t, TaskBuffer()), abs=1e-9)


def test_duplicate_is_hard_zeroed():
    p = Proposal(seed=45, injections=[ExceptionType.MATH_ERROR], n_exceptions=1)
    t = render(p)
    assert t is not None
    buf = TaskBuffer([BufferEntry(proposal=p, task=t)])
    assert task_reward(p, t, successes=2, n=8, buffer=buf) == 0.0


def test_novelty_vs_empty_buffer_is_one():
    p = Proposal(seed=46, injections=[ExceptionType.MATH_ERROR], n_exceptions=1)
    t = render(p)
    assert t is not None
    assert novelty_reward(p, t, TaskBuffer()) == pytest.approx(1.0)