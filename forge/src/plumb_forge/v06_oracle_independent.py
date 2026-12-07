"""Independent v0.6 oracle implementation.

Written against the frozen v0.6 contract rather than by importing or calling
``v06_oracle``. It intentionally uses Fraction arithmetic internally as a
separate implementation path. It still shares the schema classes so its output
can be compared mechanically; it does not import the production verifier.
"""

from __future__ import annotations

import math
from fractions import Fraction

from .schema import ExceptionType, Exception_, Severity, Verdict

SEV = {
    ExceptionType.MATH_ERROR: Severity.HIGH,
    ExceptionType.OVERPAYMENT: Severity.HIGH,
    ExceptionType.CO_EXCEEDED: Severity.HIGH,
    ExceptionType.TOTAL_MISMATCH: Severity.HIGH,
    ExceptionType.RETAINAGE_ERROR: Severity.MEDIUM,
    ExceptionType.PRIOR_PAYMENT_ERROR: Severity.MEDIUM,
    ExceptionType.WAIVER_MISSING: Severity.MEDIUM,
    ExceptionType.DOUBLE_COUNT: Severity.MEDIUM,
    ExceptionType.PERCENT_INCONSISTENT: Severity.LOW,
}


def fr(x) -> Fraction:
    return Fraction(str(x))


def cent(x) -> Fraction:
    # Values are printed to cents. This helper canonicalizes the input at its
    # printed precision, but comparisons below use the half-cent contract
    # tolerance rather than silent equality rounding of arithmetic results.
    return fr(round(float(x), 2))


def half_up_cent(x: Fraction) -> Fraction:
    return Fraction(math.floor(x * 100 + Fraction(1, 2)), 100)


def ex(t, line, observed, corrected, citation, correction):
    return Exception_(type=t, severity=SEV[t], line=line, observed=observed,
                      corrected=corrected, citation=citation, correction=correction)


def invalid_inputs(payapp, ctx) -> list[str]:
    bad = []
    def chk(name, x, allow_negative=False):
        if x is None:
            bad.append("missing:" + name)
            return
        try:
            value = float(x)
        except (TypeError, ValueError):
            bad.append("nonnumeric:" + name)
            return
        if not math.isfinite(value):
            bad.append("nonfinite:" + name)
        elif not allow_negative and value < 0:
            bad.append("negative:" + name)
    for i, ln in enumerate(payapp.lines):
        for f in ("contract_amount", "percent_complete", "this_period", "cumulative", "balance"):
            chk(f"line{i}.{f}", getattr(ln, f), allow_negative=(f in {"this_period", "balance"}))
    chk("payapp.completed_stored", payapp.completed_stored)
    chk("payapp.less_retainage", payapp.less_retainage)
    chk("payapp.prior_payments", payapp.prior_payments)
    chk("payapp.current_due", payapp.current_due, allow_negative=True)
    chk("ctx.contract_sum", ctx.contract_sum)
    chk("ctx.retainage_pct", ctx.retainage_pct)
    chk("ctx.waiver_amount", ctx.waiver_amount)
    chk("ctx.prior_payment_certified", ctx.prior_payment_certified)
    for k, v in ctx.prior_cumulative.items():
        chk("ctx.prior_cumulative." + k, v)
    for i, co in enumerate(ctx.change_orders):
        chk(f"co{i}.approved_amount", co.approved_amount)
        chk(f"co{i}.applied_amount", co.applied_amount)
    return bad


def verify_v06_independent(payapp, ctx):
    """Return ``(invalid_reasons, Verdict|None)`` under the frozen contract."""
    bad = invalid_inputs(payapp, ctx)
    if bad:
        return bad, None
    out = []
    tol = Fraction(1, 200)  # 0.005
    contract_total = Fraction(0)
    cumulative_total = Fraction(0)

    for idx, ln in enumerate(payapp.lines):
        contract = cent(ln.contract_amount)
        cumulative = cent(ln.cumulative)
        printed_this = cent(ln.this_period)
        printed_balance = cent(ln.balance)
        prior = cent(ctx.prior_cumulative.get(ln.description, 0.0))
        contract_total += contract
        cumulative_total += cumulative

        calc_this = cumulative - prior
        if abs(printed_this - calc_this) > tol:
            out.append(ex(ExceptionType.MATH_ERROR, ln.description,
                          f"this-period {printed_this}, cumulative {cumulative}, prior {prior}",
                          f"this-period {calc_this}", f"G703 line {idx+1}",
                          f"restate this-period as {calc_this}"))
        calc_balance = contract - cumulative
        if abs(printed_balance - calc_balance) > tol:
            out.append(ex(ExceptionType.MATH_ERROR, ln.description,
                          f"balance {printed_balance}", f"balance {calc_balance}",
                          f"G703 line {idx+1}", f"restate balance as {calc_balance}"))
        if cumulative > contract + tol:
            out.append(ex(ExceptionType.OVERPAYMENT, ln.description,
                          f"cumulative {cumulative} > contract {contract}",
                          f"cumulative <= {contract}", f"G703 line {idx+1}",
                          "reduce cumulative to the contract amount"))
        if contract:
            ratio = cumulative / contract
            printed = fr(ln.percent_complete)
            if abs(printed - ratio) > Fraction(1, 2000):
                rounded = Fraction(round(float(ratio) * 1000), 1000)
                direction = "overstated" if printed > ratio else "understated"
                out.append(ex(ExceptionType.PERCENT_INCONSISTENT, ln.description,
                              f"printed percent {float(printed):.3f}; cumulative/contract ratio {float(ratio):.6f} ({direction})",
                              f"percent consistent within 0.0005; rounded ratio {float(rounded):.3f}",
                              f"G703 line {idx+1}", "restate percent complete or the underlying amounts"))

    if abs(contract_total - cent(ctx.contract_sum)) > tol:
        out.append(ex(ExceptionType.TOTAL_MISMATCH, "G702 (1)",
                      f"sum of SOV {contract_total} vs contract {cent(ctx.contract_sum)}",
                      f"sum = {cent(ctx.contract_sum)}", "G702 / G703",
                      "tie the contract sum to the schedule of values"))
    if abs(cumulative_total - cent(payapp.completed_stored)) > tol:
        out.append(ex(ExceptionType.TOTAL_MISMATCH, "G702 (2)",
                      f"sum of cumulative {cumulative_total} vs completed+stored {cent(payapp.completed_stored)}",
                      f"completed+stored = {cumulative_total}", "G702 / G703",
                      "tie completed+stored to the SOV cumulative"))

    expected_ret = half_up_cent(fr(payapp.completed_stored) * fr(ctx.retainage_pct))
    if abs(cent(payapp.less_retainage) - expected_ret) > tol:
        out.append(ex(ExceptionType.RETAINAGE_ERROR, "G702 (4)",
                      f"less retainage {cent(payapp.less_retainage)}",
                      f"less retainage {expected_ret}", "G702 retainage evidence",
                      f"restate retainage as {expected_ret}"))
    expected_due = cent(payapp.completed_stored) - cent(payapp.less_retainage) - cent(payapp.prior_payments)
    if abs(cent(payapp.current_due) - expected_due) > tol:
        out.append(ex(ExceptionType.PRIOR_PAYMENT_ERROR, "G702 (8)",
                      f"current due {cent(payapp.current_due)}",
                      f"current due {expected_due}", "G702 (8)",
                      f"restate current due as {expected_due}"))
    if abs(cent(payapp.prior_payments) - cent(ctx.prior_payment_certified)) > tol:
        out.append(ex(ExceptionType.PRIOR_PAYMENT_ERROR, "prior-payment evidence",
                      f"claimed prior payments {cent(payapp.prior_payments)}; certified evidence total {cent(ctx.prior_payment_certified)}",
                      f"prior payments supported to {cent(ctx.prior_payment_certified)}",
                      "prior-payment certificate", "support the claimed prior-payment amount or restate it"))

    for co in ctx.change_orders:
        if cent(co.applied_amount) > cent(co.approved_amount) + tol:
            out.append(ex(ExceptionType.CO_EXCEEDED, f"CO {co.number}",
                          f"applied {cent(co.applied_amount)} > approved {cent(co.approved_amount)}",
                          f"applied <= {cent(co.approved_amount)}", f"change-order evidence {co.number}",
                          "cap applied to the approved entitlement"))

    for label, values in (("SOV", [l.description for l in payapp.lines]),
                          ("CO", [c.number for c in ctx.change_orders])):
        for item in sorted(set(values)):
            if values.count(item) > 1:
                line = item if label == "SOV" else f"CO {item}"
                citation = "G703" if label == "SOV" else "change-order evidence"
                out.append(ex(ExceptionType.DOUBLE_COUNT, line,
                              f"{'SOV line' if label == 'SOV' else 'change order'} listed {values.count(item)}x",
                              "listed once", citation,
                              "remove the duplicated line" if label == "SOV" else "remove the duplicated change order"))

    if cent(payapp.current_due) > cent(ctx.waiver_amount) + tol:
        out.append(ex(ExceptionType.WAIVER_MISSING, "waivers",
                      f"requested {cent(payapp.current_due)} > waiver evidence {cent(ctx.waiver_amount)}",
                      f"waiver coverage >= {cent(payapp.current_due)}", "lien-waiver evidence",
                      "obtain waiver covering the requested amount"))

    return [], Verdict(verdict="PASS" if not out else "FLAG", exceptions=out)
