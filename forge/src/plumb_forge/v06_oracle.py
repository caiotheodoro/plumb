"""Production v0.6 scan-multidoc oracle.

The v0.6 oracle is deliberately separate from ``verify.py`` because v0.6 is a
new taxonomy and evidence contract: Decimal half-up retainage, material
percent inconsistency in either direction, prior payments supported by the
prior-payment evidence page, and finite/missing numeric input validation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from .schema import ContractContext, ExceptionType, Exception_, PayApplication, Severity, Verdict
from .v06_spec import MONEY_TOLERANCE, PERCENT_TOLERANCE, TAXONOMY_V06

CENT = Decimal("0.01")
ZERO = Decimal("0")


def D(v) -> Decimal:
    """Exact decimal value of a printed float/string, without re-rounding."""
    return Decimal(str(v))


def cents(v) -> Decimal:
    return D(v).quantize(CENT, rounding=ROUND_HALF_UP)


def dec_retention(completed, pct) -> Decimal:
    return (D(completed) * D(pct)).quantize(CENT, rounding=ROUND_HALF_UP)


def _sev(t: ExceptionType) -> Severity:
    return Severity(TAXONOMY_V06[t.value]["severity"])


def _exc(t: ExceptionType, line: str, observed: str, corrected: str,
         citation: str, correction: str) -> Exception_:
    return Exception_(type=t, severity=_sev(t), line=line, observed=observed,
                      corrected=corrected, citation=citation, correction=correction)


@dataclass
class V06OracleResult:
    verdict: Verdict | None
    invalid_reasons: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.invalid_reasons and self.verdict is not None


def _finite(name: str, value, invalid: list[str], nonnegative: bool = True) -> bool:
    if value is None:
        invalid.append(f"missing:{name}")
        return False
    try:
        x = float(value)
    except (TypeError, ValueError):
        invalid.append(f"nonnumeric:{name}")
        return False
    if not math.isfinite(x):
        invalid.append(f"nonfinite:{name}")
        return False
    if nonnegative and x < 0:
        invalid.append(f"negative:{name}")
        return False
    return True


def validate_v06_inputs(payapp: PayApplication, ctx: ContractContext) -> list[str]:
    invalid: list[str] = []
    for i, line in enumerate(payapp.lines):
        for field in ("contract_amount", "percent_complete", "this_period", "cumulative", "balance"):
            # Corrections can make this-period negative and overpayment makes
            # balance negative; both are schema-valid evidence, not malformed
            # numbers. Contract/cumulative/percent remain non-negative.
            _finite(f"line{i}.{field}", getattr(line, field), invalid,
                    nonnegative=(field not in {"this_period", "balance"}))
        if float(line.percent_complete) < 0:
            invalid.append(f"negative:line{i}.percent_complete")
    for field in ("completed_stored", "less_retainage", "prior_payments", "current_due"):
        # current_due can legitimately be negative after overpayment; validate
        # finiteness but not sign.
        _finite(f"payapp.{field}", getattr(payapp, field), invalid,
                nonnegative=(field != "current_due"))
    _finite("ctx.contract_sum", ctx.contract_sum, invalid)
    _finite("ctx.retainage_pct", ctx.retainage_pct, invalid)
    _finite("ctx.waiver_amount", ctx.waiver_amount, invalid)
    _finite("ctx.prior_payment_certified", ctx.prior_payment_certified, invalid)
    for desc, prior in ctx.prior_cumulative.items():
        _finite(f"ctx.prior_cumulative.{desc}", prior, invalid)
    for j, co in enumerate(ctx.change_orders):
        _finite(f"co{j}.approved_amount", co.approved_amount, invalid)
        _finite(f"co{j}.applied_amount", co.applied_amount, invalid)
    return invalid


def verify_v06(payapp: PayApplication, ctx: ContractContext) -> V06OracleResult:
    """Verify the evidence semantics represented by the five v0.6 pages.

    Equality is cent-exact with the registered half-cent tolerance. Percent
    inconsistency compares the printed three-decimal percent with the ratio of
    the printed cent-exact cumulative and contract amount; the fixed absolute
    tolerance is 0.0005 and equality is not an exception.
    """
    invalid = validate_v06_inputs(payapp, ctx)
    if invalid:
        return V06OracleResult(None, invalid)

    out: list[Exception_] = []
    sum_contract = ZERO
    sum_cumulative = ZERO
    tol = Decimal(str(MONEY_TOLERANCE))

    for i, line in enumerate(payapp.lines):
        contract = cents(line.contract_amount)
        cumulative = cents(line.cumulative)
        this_period = cents(line.this_period)
        balance = cents(line.balance)
        prior = cents(ctx.prior_cumulative.get(line.description, 0.0))
        sum_contract += contract
        sum_cumulative += cumulative

        expected_this = (cumulative - prior).quantize(CENT)
        if abs(this_period - expected_this) > tol:
            out.append(_exc(ExceptionType.MATH_ERROR, line.description,
                            f"this-period {this_period}, cumulative {cumulative}, prior {prior}",
                            f"this-period {expected_this}", f"G703 line {i+1}",
                            f"restate this-period as {expected_this}"))
        expected_balance = (contract - cumulative).quantize(CENT)
        if abs(balance - expected_balance) > tol:
            out.append(_exc(ExceptionType.MATH_ERROR, line.description,
                            f"balance {balance}", f"balance {expected_balance}",
                            f"G703 line {i+1}", f"restate balance as {expected_balance}"))
        if cumulative > contract + tol:
            out.append(_exc(ExceptionType.OVERPAYMENT, line.description,
                            f"cumulative {cumulative} > contract {contract}",
                            f"cumulative <= {contract}", f"G703 line {i+1}",
                            "reduce cumulative to the contract amount"))
        if contract > ZERO:
            ratio = cumulative / contract
            printed_pct = D(line.percent_complete)
            if abs(printed_pct - ratio) > Decimal(str(PERCENT_TOLERANCE)):
                direction = "overstated" if printed_pct > ratio else "understated"
                corrected_pct = ratio.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
                out.append(_exc(ExceptionType.PERCENT_INCONSISTENT, line.description,
                                f"printed percent {printed_pct:.3f}; cumulative/contract ratio {ratio:.6f} ({direction})",
                                f"percent consistent within {PERCENT_TOLERANCE}; rounded ratio {corrected_pct}",
                                f"G703 line {i+1}", "restate percent complete or the underlying amounts"))

    if abs(sum_contract - cents(ctx.contract_sum)) > tol:
        out.append(_exc(ExceptionType.TOTAL_MISMATCH, "G702 (1)",
                        f"sum of SOV {sum_contract} vs contract {cents(ctx.contract_sum)}",
                        f"sum = {cents(ctx.contract_sum)}", "G702 / G703",
                        "tie the contract sum to the schedule of values"))
    if abs(sum_cumulative - cents(payapp.completed_stored)) > tol:
        out.append(_exc(ExceptionType.TOTAL_MISMATCH, "G702 (2)",
                        f"sum of cumulative {sum_cumulative} vs completed+stored {cents(payapp.completed_stored)}",
                        f"completed+stored = {sum_cumulative}", "G702 / G703",
                        "tie completed+stored to the SOV cumulative"))

    expected_ret = dec_retention(payapp.completed_stored, ctx.retainage_pct)
    if abs(cents(payapp.less_retainage) - expected_ret) > tol:
        out.append(_exc(ExceptionType.RETAINAGE_ERROR, "G702 (4)",
                        f"less retainage {cents(payapp.less_retainage)}",
                        f"less retainage {expected_ret}", "G702 retainage evidence",
                        f"restate retainage as {expected_ret}"))

    expected_due = (cents(payapp.completed_stored) - cents(payapp.less_retainage)
                    - cents(payapp.prior_payments)).quantize(CENT)
    if abs(cents(payapp.current_due) - expected_due) > tol:
        out.append(_exc(ExceptionType.PRIOR_PAYMENT_ERROR, "G702 (8)",
                        f"current due {cents(payapp.current_due)}",
                        f"current due {expected_due}", "G702 (8)",
                        f"restate current due as {expected_due}"))

    certified = cents(ctx.prior_payment_certified)
    claimed = cents(payapp.prior_payments)
    if abs(claimed - certified) > tol:
        out.append(_exc(ExceptionType.PRIOR_PAYMENT_ERROR, "prior-payment evidence",
                        f"claimed prior payments {claimed}; certified evidence total {certified}",
                        f"prior payments supported to {certified}", "prior-payment certificate",
                        "support the claimed prior-payment amount or restate it"))

    for co in ctx.change_orders:
        if cents(co.applied_amount) > cents(co.approved_amount) + tol:
            out.append(_exc(ExceptionType.CO_EXCEEDED, f"CO {co.number}",
                            f"applied {cents(co.applied_amount)} > approved {cents(co.approved_amount)}",
                            f"applied <= {cents(co.approved_amount)}", f"change-order evidence {co.number}",
                            "cap applied to the approved entitlement"))

    seen: dict[str, int] = {}
    for line in payapp.lines:
        seen[line.description] = seen.get(line.description, 0) + 1
    for desc, count in seen.items():
        if count > 1:
            out.append(_exc(ExceptionType.DOUBLE_COUNT, desc,
                            f"SOV line listed {count}x", "listed once", "G703",
                            "remove the duplicated line"))
    seen_co: dict[str, int] = {}
    for co in ctx.change_orders:
        seen_co[co.number] = seen_co.get(co.number, 0) + 1
    for number, count in seen_co.items():
        if count > 1:
            out.append(_exc(ExceptionType.DOUBLE_COUNT, f"CO {number}",
                            f"change order listed {count}x", "listed once", "change-order evidence",
                            "remove the duplicated change order"))

    if cents(payapp.current_due) > cents(ctx.waiver_amount) + tol:
        out.append(_exc(ExceptionType.WAIVER_MISSING, "waivers",
                        f"requested {cents(payapp.current_due)} > waiver evidence {cents(ctx.waiver_amount)}",
                        f"waiver coverage >= {cents(payapp.current_due)}", "lien-waiver evidence",
                        "obtain waiver covering the requested amount"))

    return V06OracleResult(Verdict(verdict="PASS" if not out else "FLAG", exceptions=out), [])


def oracle_gate_v06(payapp: PayApplication, ctx: ContractContext, injected: set[ExceptionType]) -> bool:
    result = verify_v06(payapp, ctx)
    if not result.valid:
        return False
    return {e.type for e in result.verdict.exceptions} == set(injected)


def verify_task_v06(task) -> Verdict:
    result = verify_v06(task.payapp, task.context)
    if not result.valid:
        raise ValueError("v0.6 task is schema-invalid: " + ",".join(result.invalid_reasons))
    return result.verdict
