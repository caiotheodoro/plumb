"""Payforge verifier-as-oracle: recompute every line of the pay app.

Sources: AIA G702/G703, standard retainage/prompt-pay conventions.
The oracle recomputes arithmetic and entitlement checks from the structured
fields per CONTRACTS.md §3.
"""

from __future__ import annotations

from .schema import (
    ContractContext,
    ExceptionType,
    Exception_,
    PayApplication,
    Severity,
    Verdict,
)

_SEV = {
    ExceptionType.MATH_ERROR: Severity.HIGH,
    ExceptionType.OVERPAYMENT: Severity.HIGH,
    ExceptionType.CO_EXCEEDED: Severity.HIGH,
    ExceptionType.TOTAL_MISMATCH: Severity.HIGH,
    ExceptionType.RETAINAGE_ERROR: Severity.MEDIUM,
    ExceptionType.PRIOR_PAYMENT_ERROR: Severity.MEDIUM,
    ExceptionType.WAIVER_MISSING: Severity.MEDIUM,
    ExceptionType.DOUBLE_COUNT: Severity.MEDIUM,
    ExceptionType.PERCENT_OVERSTATED: Severity.LOW,
}


def _exc(t: ExceptionType, line: str, observed: str, corrected: str,
         citation: str, correction: str) -> Exception_:
    return Exception_(type=t, severity=_SEV[t], line=line, observed=observed,
                      corrected=corrected, citation=citation, correction=correction)


def verify(payapp: PayApplication, ctx: ContractContext) -> Verdict:
    out: list[Exception_] = []
    sums = {"contract": 0.0, "cumulative": 0.0, "this_period": 0.0}
    for i, line in enumerate(payapp.lines):
        sums["contract"] += line.contract_amount
        sums["cumulative"] += line.cumulative
        sums["this_period"] += line.this_period
        prior = ctx.prior_cumulative.get(line.description, 0.0)

        exp_this = round(line.cumulative - prior, 2)
        if abs(line.this_period - exp_this) > 0.005:
            out.append(_exc(ExceptionType.MATH_ERROR, line.description,
                            f"this-period {line.this_period:g}, cumulative {line.cumulative:g}, prior {prior:g}",
                            f"this-period {exp_this:g}",
                            f"G703 line {i+1}",
                            f"restate this-period as {exp_this:g}"))
        exp_bal = round(line.contract_amount - line.cumulative, 2)
        if abs(line.balance - exp_bal) > 0.005:
            out.append(_exc(ExceptionType.MATH_ERROR, line.description,
                            f"balance {line.balance:g}",
                            f"balance {exp_bal:g}",
                            f"G703 line {i+1}",
                            f"restate balance as {exp_bal:g}"))
        if line.cumulative > line.contract_amount + 0.005:
            out.append(_exc(ExceptionType.OVERPAYMENT, line.description,
                            f"cumulative {line.cumulative:g} > contract {line.contract_amount:g}",
                            f"cumulative <= {line.contract_amount:g}",
                            f"G703 line {i+1}",
                            "reduce cumulative to the contract amount"))
        if line.percent_complete > 1.0 + 1e-9:
            out.append(_exc(ExceptionType.PERCENT_OVERSTATED, line.description,
                            f"% complete {line.percent_complete:.3f}",
                            "<= 1.0", f"G703 line {i+1}",
                            "cap percent complete at 100%"))

    if abs(sums["contract"] - ctx.contract_sum) > 0.005:
        out.append(_exc(ExceptionType.TOTAL_MISMATCH, "G702 (1)",
                        f"sum of SOV {sums['contract']:g} vs contract {ctx.contract_sum:g}",
                        f"sum = {ctx.contract_sum:g}", "G702 / G703",
                        "tie the contract sum to the schedule of values"))
    if abs(sums["cumulative"] - payapp.completed_stored) > 0.005:
        out.append(_exc(ExceptionType.TOTAL_MISMATCH, "G702 (2)",
                        f"sum of cumulative {sums['cumulative']:g} vs completed+stored {payapp.completed_stored:g}",
                        f"completed+stored = {sums['cumulative']:g}", "G702 / G703",
                        "tie completed+stored to the SOV cumulative"))

    exp_ret = round(payapp.completed_stored * ctx.retainage_pct, 2)
    if abs(payapp.less_retainage - exp_ret) > 0.005:
        out.append(_exc(ExceptionType.RETAINAGE_ERROR, "G702 (4)",
                        f"less retainage {payapp.less_retainage:g}",
                        f"less retainage {exp_ret:g}",
                        f"G702 / {ctx.retainage_pct:.0%} retainage",
                        f"restate retainage as {exp_ret:g}"))

    exp_due = round(payapp.completed_stored - payapp.less_retainage -
                    payapp.prior_payments, 2)
    if abs(payapp.current_due - exp_due) > 0.005:
        out.append(_exc(ExceptionType.PRIOR_PAYMENT_ERROR, "G702 (8)",
                        f"current due {payapp.current_due:g}",
                        f"current due {exp_due:g}", "G702 (8)",
                        f"restate current due as {exp_due:g}"))

    for co in ctx.change_orders:
        if co.applied_amount > co.approved_amount + 0.005:
            out.append(_exc(ExceptionType.CO_EXCEEDED, f"CO {co.number}",
                            f"applied {co.applied_amount:g} > approved {co.approved_amount:g}",
                            f"applied <= {co.approved_amount:g}",
                            f"CO {co.number}", "cap applied to the approved entitlement"))

    seen_desc: dict[str, int] = {}
    for line in payapp.lines:
        seen_desc[line.description] = seen_desc.get(line.description, 0) + 1
    for desc, n in seen_desc.items():
        if n > 1:
            amts = {round(l.contract_amount, 2)
                    for l in payapp.lines if l.description == desc}
            if len(amts) == 1:
                out.append(_exc(ExceptionType.DOUBLE_COUNT, desc,
                                f"listed {n}x at {amts.pop():g}",
                                "listed once", "G703",
                                "remove the duplicated line"))

    if payapp.current_due > ctx.waiver_amount + 0.005:
        out.append(_exc(ExceptionType.WAIVER_MISSING, "waivers",
                        f"requested {payapp.current_due:g} > waiver coverage {ctx.waiver_amount:g}",
                        f"waiver coverage >= {payapp.current_due:g}",
                        "waiver packet", "obtain waiver covering the requested amount"))

    return Verdict(verdict="PASS" if not out else "FLAG", exceptions=out)


def types_of(verdict: Verdict) -> set[ExceptionType]:
    return {e.type for e in verdict.exceptions}


def oracle_gate(payapp: PayApplication, ctx: ContractContext,
                injected: set[ExceptionType]) -> bool:
    return types_of(verify(payapp, ctx)) == injected