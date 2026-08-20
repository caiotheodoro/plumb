"""Configurable state retainage/prompt-pay rule registry (P1).

Generator-realism only: samples a state to derive retainage behavior. The
"DEFAULT" state reproduces the flat-percentage behavior of CONTRACTS.md §3
exactly, so the fixed contract and all existing tests stay green.

Sources (retainage/prompt-pay conventions, general summary — verify before
relying on any figure):
- CA: standard private-work retainage 5%, 10% on failure to file
  (California Civil Code §8810; prompt-pay Civil Code §8800).
- TX: retainage allowed on private contracts only as agreed
  (Texas Property Code §53.101 et seq., prompt pay §28.001).
- WA: retainage required up to 5% but must cease once work is 50% complete
  (Washington RCW 60.28.011).
- DEFAULT: flat retainage_pct as in CONTRACTS.md §3 (no registry behavior).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetainageRule:
    pct: float
    stop_at_completion: float | None = None  # retainage ceases above this % complete
    note: str = ""


@dataclass(frozen=True)
class StateRule:
    state: str
    retainage: RetainageRule
    prompt_pay_days: int | None = None
    prompt_pay_note: str = ""


REGISTRY: dict[str, StateRule] = {
    "DEFAULT": StateRule(
        state="DEFAULT",
        retainage=RetainageRule(pct=0.10),
        prompt_pay_days=None,
        prompt_pay_note="flat retainage per CONTRACTS.md §3",
    ),
    "CA": StateRule(
        state="CA",
        retainage=RetainageRule(pct=0.05),
        prompt_pay_days=30,
        prompt_pay_note="CA Civ Code §8800; 5% private-work retainage §8810",
    ),
    "TX": StateRule(
        state="TX",
        retainage=RetainageRule(pct=0.10),
        prompt_pay_days=35,
        prompt_pay_note="TX Prop Code §28.001 prompt pay; retainage as agreed",
    ),
    "WA": StateRule(
        state="WA",
        retainage=RetainageRule(pct=0.05, stop_at_completion=0.5),
        prompt_pay_days=20,
        prompt_pay_note="WA RCW 60.28.011: retainage ceases at 50% complete",
    ),
}


def get(state: str) -> StateRule:
    return REGISTRY.get(state.upper(), REGISTRY["DEFAULT"])


def states() -> list[str]:
    return sorted(REGISTRY)


def effective_retainage_pct(rule: StateRule, overall_completion: float) -> float:
    """Retainage pct a given state rule applies at the project's % complete."""
    pct = rule.retainage.pct
    stop = rule.retainage.stop_at_completion
    if stop is not None and overall_completion >= stop:
        return 0.0
    return pct
