"""Plumb curriculum schema: the proposer's task-type/difficulty parameter vector.

The Ornith-1.5 proposer does not generate raw dollar figures (a 9B model is a
weak arithmetic generator). It proposes *curriculum knobs* — the injection set,
difficulty, SOV shape, state — and plumb_forge.generate renders them into a
concrete, oracle-gated pay application. This mirrors Ornith's "propose task
type + difficulty" stage while keeping validity near-deterministic.

Difficulty is the single operative difficulty knob: the forge generator
automatically uses near-miss (off-by-one-cent) deltas and more decoy lines at
difficulty >= 0.6. There is no separate "delta mode" curriculum knob — that
choice is an implementation detail of difficulty.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from plumb_forge.schema import ExceptionType


class Scaffold(BaseModel):
    """Optional structured solver hint recorded for the study (no mechanical
    effect on validity — the oracle verifies content, not the scaffold)."""

    extraction: str = "sov_table"  # which section to read first
    checks: list[str] = Field(default_factory=list)  # verification checks to run


class Proposal(BaseModel):
    """Parameter vector the proposer chooses for one curriculum task."""

    seed: int = Field(ge=0, lt=2**31)
    n_lines: int = Field(default=6, ge=4, le=8)
    n_decoy: int = Field(default=0, ge=0, le=3)
    n_exceptions: int = Field(default=1, ge=0, le=2)
    injections: list[ExceptionType] = Field(default_factory=list)
    difficulty: float = Field(default=0.5, ge=0.0, le=1.0)
    state: str = "DEFAULT"  # rule-registry state; "" lets the generator sample
    rationale: str = ""  # proposer free text, kept for the study
    scaffold: Scaffold | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "Proposal":
        if self.injections and len(self.injections) != self.n_exceptions:
            raise ValueError("n_exceptions must equal len(injections)")
        return self

    def type_key(self) -> str:
        """Canonical curriculum key for novelty/diversity tracking."""
        inj = ",".join(sorted(t.value for t in self.injections))
        return f"{self.difficulty:.2f}|{self.n_lines}|{self.n_decoy}|{self.state}|{inj}"


class CurriculumRecord(BaseModel):
    """One scored proposal from a propose/sweep run."""

    proposal: Proposal
    valid: bool = False
    frontier: float = 0.0
    novelty: float = 0.0
    reward: float = 0.0
    anchor_match: float | None = None  # deployment-match term M (anchored runs)
    task_id: str | None = None
    signature: str | None = None
    successes: int = 0
    rollouts: int = 0


def schema_description() -> str:
    """Human-readable JSON schema for the proposer prompt."""
    from plumb_forge.schema import HISTORICAL_EXCEPTION_TYPES
    types = [e.value for e in HISTORICAL_EXCEPTION_TYPES]
    return (
        '{"seed": <int>, "n_lines": <int 4-8>, "n_decoy": <int 0-3>, '
        '"n_exceptions": <int 0-2>, "injections": [<0-2 of '
        + ", ".join(types)
        + '>], "difficulty": <float 0.0-1.0>, "state": <"DEFAULT"|"CA"|"TX"|"WA">, '
        '"rationale": "<why this task is on the frontier>", '
        '"scaffold": {"extraction": "<sov_table|summary_block|both>", '
        '"checks": ["<sum_check|retainage_check|entitlement_check|waiver_check>"]}}'
    )