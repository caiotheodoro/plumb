"""GRPO math: group advantages + DAPO decoupled clip."""

from __future__ import annotations

import math

import pytest

from plumb_curriculum.grpo import (
    decoupled_clip,
    group_advantages,
    grpo_loss,
    ratio_bounds,
)


def test_group_advantages_zero_mean():
    adv = group_advantages([1.0, 1.0, 1.0])
    assert all(abs(a) < 1e-9 for a in adv)


def test_group_advantages_ordering():
    rewards = [0.0, 0.5, 1.0]
    adv = group_advantages(rewards)
    assert adv[0] < 0 < adv[2]
    assert adv[1] == pytest.approx(0.0, abs=1e-9)
    assert abs(sum(adv)) < 1e-9  # centered


def test_group_advantages_scale_invariant():
    a = group_advantages([1.0, 2.0, 3.0])
    b = group_advantages([10.0, 20.0, 30.0])
    # The +eps stabilizer inside the std makes it approximately (not exactly)
    # scale-invariant; allow that slack.
    assert a == pytest.approx(b, abs=1e-3)


def test_decoupled_clip_bounds():
    lo, hi = ratio_bounds(0.2, 1.0)
    assert decoupled_clip(0.5) == pytest.approx(lo)  # 0.5 < 0.8 -> clamped low
    assert decoupled_clip(1.5) == pytest.approx(1.5)  # inside [0.8, 2.0]
    assert decoupled_clip(3.0) == pytest.approx(hi)  # clamped high
    assert decoupled_clip(1.0) == pytest.approx(1.0)


def test_grpo_loss_reduces_high_advantage_tokens():
    # Same completions; policy that assigns higher logprob to a high-advantage
    # completion should yield a lower (better) loss.
    old = [[math.log(0.5)], [math.log(0.5)]]  # two one-token completions
    adv = [1.0, -1.0]
    loss_prefer_first = grpo_loss(
        [[math.log(0.8)], [math.log(0.2)]], old, adv)
    loss_prefer_second = grpo_loss(
        [[math.log(0.2)], [math.log(0.8)]], old, adv)
    assert loss_prefer_first < loss_prefer_second


def test_grpo_loss_clip_prevents_runaway():
    # Extreme ratio (exp(new-old) huge) must be clipped, so the loss is bounded
    # by the high clip rather than growing without limit.
    adv = [1.0]
    clipped = grpo_loss([[math.log(0.999)]], [[math.log(0.001)]], adv)
    _, hi = ratio_bounds(0.2, 1.0)
    assert clipped == pytest.approx(-hi)  # -clip(ratio)*adv, ratio clamped to 1+eps_high


def test_grpo_loss_empty():
    assert grpo_loss([], [], []) == 0.0


def test_torch_twin_matches_python():
    torch = pytest.importorskip("torch")
    from plumb_curriculum.grpo import grpo_loss_torch
    new = [[math.log(0.8), math.log(0.3)], [math.log(0.2), math.log(0.7)]]
    old = [[math.log(0.5), math.log(0.5)], [math.log(0.5), math.log(0.5)]]
    adv = [1.0, -1.0]
    expected = grpo_loss(new, old, adv)
    nt = torch.tensor(new)
    ot = torch.tensor(old)
    got = grpo_loss_torch(nt, ot, adv).item()
    assert got == pytest.approx(expected, abs=1e-6)
