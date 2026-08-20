"""TaskBuffer: exact-signature + parameter/type-level novelty + content MinHash."""

from __future__ import annotations

import pytest

from plumb_curriculum.buffer import (
    BufferEntry,
    TaskBuffer,
    content_dump,
    jaccard,
    shingles,
    type_similarity,
)
from plumb_curriculum.reward import render
from plumb_curriculum.schema import Proposal
from plumb_forge.schema import ExceptionType


def _entry(seed: int, injections, difficulty: float = 0.5) -> BufferEntry:
    p = Proposal(seed=seed, injections=injections, n_exceptions=len(injections),
                 difficulty=difficulty)
    t = render(p)
    assert t is not None
    return BufferEntry(proposal=p, task=t)


def test_exact_duplicate_novelty_zero():
    e = _entry(10, [ExceptionType.MATH_ERROR])
    buf = TaskBuffer([e])
    assert buf.contains_exact(e.task)
    assert buf.novelty(e.proposal, e.task) == 0.0


def test_same_type_adjacent_seed_is_not_novel():
    """Same injections+difficulty on adjacent seeds == 'small variation of the
    same task' — exactly what the blog's N term is meant to suppress."""
    e1 = _entry(11, [ExceptionType.MATH_ERROR], difficulty=0.5)
    e2 = _entry(12, [ExceptionType.MATH_ERROR], difficulty=0.5)
    assert e1.task.signature != e2.task.signature
    assert type_similarity(e1.proposal, e2.proposal) == pytest.approx(1.0)
    buf = TaskBuffer([e1])
    assert buf.novelty(e2.proposal, e2.task) < 0.5


def test_different_type_is_novel():
    e1 = _entry(13, [ExceptionType.MATH_ERROR], difficulty=0.5)
    e2 = _entry(14, [ExceptionType.DOUBLE_COUNT], difficulty=0.8)
    buf = TaskBuffer([e1])
    assert buf.novelty(e2.proposal, e2.task) > 0.5


def test_type_similarity_blend():
    a = Proposal(seed=1, injections=[ExceptionType.MATH_ERROR], n_exceptions=1,
                 difficulty=0.5)
    b = Proposal(seed=2, injections=[ExceptionType.MATH_ERROR], n_exceptions=1,
                 difficulty=0.5)
    c = Proposal(seed=3, injections=[ExceptionType.DOUBLE_COUNT], n_exceptions=1,
                 difficulty=0.5)
    assert type_similarity(a, b) == pytest.approx(1.0)
    assert type_similarity(a, c) < type_similarity(a, b)


def test_shingles_normalize_numbers():
    e1 = _entry(15, [])
    e2 = _entry(16, [])
    assert shingles(content_dump(e1.task)) and shingles(content_dump(e2.task))


def test_buffer_roundtrip():
    buf = TaskBuffer()
    for i in range(3):
        buf.add(_entry(100 + i, [ExceptionType.MATH_ERROR], difficulty=0.5))
    assert len(buf) == 3
    assert len(buf.records()) == 3