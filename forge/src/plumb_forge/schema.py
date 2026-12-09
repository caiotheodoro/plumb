"""Plumb canonical model. Mirrors CONTRACTS.md §1–§2.

A task is a PayApplication (G702 summary + G703 SOV) + ContractContext
(contract SOV, prior approved cumulative per line, change orders, retainage,
waivers). The oracle recomputes every line; the generator builds a valid app
then injects N exceptions and runs the self-check gate.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, model_serializer


class Severity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


SEVERITY_WEIGHTS: dict[Severity, float] = {
    Severity.HIGH: 1.0,
    Severity.MEDIUM: 0.6,
    Severity.LOW: 0.3,
}


class ExceptionType(str, Enum):
    MATH_ERROR = "MATH_ERROR"
    OVERPAYMENT = "OVERPAYMENT"
    CO_EXCEEDED = "CO_EXCEEDED"
    TOTAL_MISMATCH = "TOTAL_MISMATCH"
    RETAINAGE_ERROR = "RETAINAGE_ERROR"
    PRIOR_PAYMENT_ERROR = "PRIOR_PAYMENT_ERROR"
    WAIVER_MISSING = "WAIVER_MISSING"
    DOUBLE_COUNT = "DOUBLE_COUNT"
    PERCENT_OVERSTATED = "PERCENT_OVERSTATED"
    # v0.6 scan-multidoc replaces PERCENT_OVERSTATED; the old id remains
    # for historical artifacts and is never injected into v0.6.
    PERCENT_INCONSISTENT = "PERCENT_INCONSISTENT"


EXCEPTION_WEIGHTS: dict[ExceptionType, float] = {
    ExceptionType.MATH_ERROR: 1.0,
    ExceptionType.OVERPAYMENT: 1.0,
    ExceptionType.CO_EXCEEDED: 1.0,
    ExceptionType.TOTAL_MISMATCH: 1.0,
    ExceptionType.RETAINAGE_ERROR: 0.6,
    ExceptionType.PRIOR_PAYMENT_ERROR: 0.6,
    ExceptionType.WAIVER_MISSING: 0.6,
    ExceptionType.DOUBLE_COUNT: 0.6,
    ExceptionType.PERCENT_OVERSTATED: 0.3,
    ExceptionType.PERCENT_INCONSISTENT: 0.3,
}

# v0.2-v0.5 historical taxonomy. v0.6-only types must never enter
# historical generators, floors, training rows, or text prompts.
HISTORICAL_EXCEPTION_TYPES = tuple(
    x for x in ExceptionType if x != ExceptionType.PERCENT_INCONSISTENT)


class SOVLine(BaseModel):
    description: str
    contract_amount: FiniteFloat
    percent_complete: FiniteFloat  # 0..1
    this_period: FiniteFloat
    cumulative: FiniteFloat
    balance: FiniteFloat


class ChangeOrder(BaseModel):
    number: str
    approved_amount: FiniteFloat
    applied_amount: FiniteFloat


class ContractContext(BaseModel):
    contract_sum: FiniteFloat
    retainage_pct: FiniteFloat
    prior_cumulative: dict[str, FiniteFloat]  # line description -> prior cumulative
    change_orders: list[ChangeOrder] = Field(default_factory=list)
    waiver_amount: FiniteFloat = 0.0
    # v0.6 evidence-page total for payments certified before this application.
    # None preserves pre-v0.6 files byte-identically; v0.6 always populates it.
    prior_payment_certified: FiniteFloat | None = None
    state: str = "DEFAULT"       # rule-registry state; DEFAULT == flat CONTRACTS §3
    difficulty: FiniteFloat = 0.5  # generation difficulty 0..1 (drives augmentation)

    @model_serializer(mode="wrap")
    def _omit_unset_evidence(self, handler):
        d = handler(self)
        if d.get("prior_payment_certified") is None:
            d.pop("prior_payment_certified", None)
        return d


class PayApplication(BaseModel):
    lines: list[SOVLine] = Field(default_factory=list)
    completed_stored: FiniteFloat  # G702 line 2
    less_retainage: FiniteFloat    # G702 line 4
    prior_payments: FiniteFloat    # G702 line 6
    current_due: FiniteFloat       # G702 line 8


class Exception_(BaseModel):
    type: ExceptionType
    severity: Severity
    line: str
    observed: str
    corrected: str
    citation: str
    correction: str


# CONTRACTS.md §1 declares exactly two verdict strings. Anything else a
# model emits is not a verdict; accepting it would score a string outside
# the declared vocabulary as if it were one. `Verdict` therefore validates
# the vocabulary itself: an out-of-vocabulary string fails validation at the
# parse seam, where it becomes a parse miss ("unparseable = miss", §6),
# never a silently coerced PASS/FLAG or a third outcome.
VERDICT_VOCABULARY = ("PASS", "FLAG")


class Verdict(BaseModel):
    verdict: Literal["PASS", "FLAG"]
    exceptions: list[Exception_] = Field(default_factory=list)


class Task(BaseModel):
    task_id: str
    seed: int
    payapp: PayApplication
    context: ContractContext
    image_payapp_sha256: str
    expected: Verdict
    signature: str
    difficulty: FiniteFloat = 0.5
    partition: str = "pilot"  # "train" | "val" | "benchmark" | "pilot"
    # Provenance of the position mode (docs/DECISIONS.md, benchmark v0.3).
    # Both are None on a fixed-position (v0.2) task and are then left out of
    # the serialized form, so a v0.2 task file is byte-identical to the one
    # written before these fields existed.
    benchmark_version: str | None = None
    position_seed: int | None = None
    # Benchmark v0.4 only (docs/DECISIONS.md R13): seed of the cue stream.
    cue_seed: int | None = None
    # v0.6 scan-layout stream seed. Omitted on earlier versions.
    layout_seed: int | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_provenance(self, handler):
        d = handler(self)
        for k in ("benchmark_version", "position_seed", "cue_seed", "layout_seed"):
            if d.get(k) is None:
                d.pop(k, None)
        return d
