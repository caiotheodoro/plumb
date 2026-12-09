"""Residual-error policy for retargeted D (1.7B error mass, not linear placeholder)."""

from __future__ import annotations

import json

from plumb_forge.schema import ExceptionType

from plumb_curriculum.policies import error_profile, load_error_profile
from plumb_curriculum.reward import render as render_proposal
from plumb_curriculum.schema import Proposal


def test_error_profile_uses_count_rates():
    p_fn = error_profile({"by_count": {"0": 0.9, "1": 0.4, "2": 0.15}, "default": 0.5})
    pass_t = render_proposal(Proposal(seed=1, injections=[], n_exceptions=0, difficulty=0.3))
    hard_t = render_proposal(Proposal(
        seed=2, injections=[ExceptionType.MATH_ERROR, ExceptionType.OVERPAYMENT],
        n_exceptions=2, difficulty=0.8))
    assert pass_t is not None and hard_t is not None
    assert p_fn(pass_t) == 0.9
    assert p_fn(hard_t) == 0.15


def test_load_error_profile_json(tmp_path):
    p = tmp_path / "err.json"
    p.write_text(json.dumps({"by_count": {"0": 0.8, "1": 0.3}, "default": 0.5}))
    fn = load_error_profile(str(p))
    t = render_proposal(Proposal(seed=3, injections=[ExceptionType.MATH_ERROR],
                                 n_exceptions=1, difficulty=0.5))
    assert t is not None
    assert fn(t) == 0.3
