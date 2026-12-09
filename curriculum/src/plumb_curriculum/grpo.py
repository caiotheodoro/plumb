"""Proposer GRPO math: group-relative advantages + DAPO decoupled clip.

GRPO (DeepSeekMath) computes advantages group-normalized per prompt. The
methodology (§3.2) uses a DAPO-style decoupled clip: the policy ratio is
bounded to [1 - eps_low, 1 + eps_high] (eps_low=0.2, eps_high=1.0) so
low-probability tokens are not driven to zero and the surrogate is not
suppressed once the ratio passes the high clip. Dr.GRPO drops per-token
length normalization — proposals are short, fixed-shape JSON, so length plays
no role.

All functions are pure (lists of floats) and unit-testable without torch; the
Modal trainer converts torch logprobs into these shapes.
"""

from __future__ import annotations

import math


def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float]:
    """(r - mean) / (std + eps) within one prompt's rollout group."""
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var + eps)
    return [(r - mean) / std for r in rewards]


def decoupled_clip(ratio: float, eps_low: float = 0.2,
                   eps_high: float = 1.0) -> float:
    """DAPO decoupled clip: clamp ratio to [1-eps_low, 1+eps_high]."""
    return min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)


def grpo_loss(new_logps: list[list[float]], old_logps: list[list[float]],
              advantages: list[float], eps_low: float = 0.2,
              eps_high: float = 1.0) -> float:
    """Mean negative decoupled-clip surrogate over all sampled tokens.

    new_logps/old_logps: per-token log-probs per completion (completion i has
    len tokens); advantages: one scalar per completion, broadcast to its
    tokens. Loss = -mean(clip(exp(new-old)) * advantage).
    """
    total = 0.0
    count = 0
    for nl, ol, adv in zip(new_logps, old_logps, advantages, strict=False):
        for n, o in zip(nl, ol, strict=False):
            ratio = math.exp(n - o)
            total += decoupled_clip(ratio, eps_low, eps_high) * adv
            count += 1
    return -total / count if count else 0.0


def ratio_bounds(eps_low: float = 0.2, eps_high: float = 1.0) -> tuple[float, float]:
    return (1.0 - eps_low, 1.0 + eps_high)


def grpo_loss_torch(new_logps, old_logps, advantages, eps_low: float = 0.2,
                    eps_high: float = 1.0):
    """Torch twin of grpo_loss for the trainer (keeps gradients flowing).

    new_logps/old_logps: [B, T] per-token log-prob tensors of the completion
    tokens; advantages: [B] group advantages (broadcast to all of a row's
    tokens). Same math as grpo_loss — the pure-python version is the spec and
    is unit-tested; this one is what backprop actually runs.
    """
    import torch

    ratios = torch.exp(new_logps - old_logps.detach())
    clipped = torch.clamp(ratios, min=1.0 - eps_low, max=1.0 + eps_high)
    adv = torch.as_tensor(advantages, dtype=clipped.dtype, device=clipped.device)
    adv = adv.unsqueeze(1).expand_as(clipped)
    return -(clipped * adv).mean()
