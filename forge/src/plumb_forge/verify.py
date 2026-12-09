"""Plumb verifier-as-oracle: recompute every line of the pay app.

Sources: AIA G702/G703, standard retainage/prompt-pay conventions.
The oracle recomputes arithmetic and entitlement checks from the structured
fields per CONTRACTS.md §3.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal

from .schema import (
    ContractContext,
    Exception_,
    ExceptionType,
    PayApplication,
    Severity,
    SOVLine,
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
    ExceptionType.PERCENT_INCONSISTENT: Severity.LOW,
}


def _money(v: float) -> str:
    """Gold money figure at full cent precision. Never `:g`.

    `:g` keeps six significant digits, so every figure of $10,000 or more
    lost its cents ("71094.29" -> "71094.3") and figures over ~$1M went to
    scientific notation. The scorer compares corrected figures at a 0.005
    tolerance, so 650 of the 780 monetary gold figures on the seed-777
    benchmark rejected the true value (docs/DECISIONS.md, benchmark v0.2).
    Same defect, same fix, as `generate._money` for the rendered scan; no
    thousands separator here because the scorer strips commas anyway and the
    gold strings are training targets.
    """
    return f"{v:.2f}"


def _exc(t: ExceptionType, line: str, observed: str, corrected: str,
         citation: str, correction: str) -> Exception_:
    return Exception_(type=t, severity=_SEV[t], line=line, observed=observed,
                      corrected=corrected, citation=citation, correction=correction)


_CENT = Decimal("0.01")


class NonFiniteInputError(ValueError):
    """A pay-application numeric input is NaN, infinite, or non-numeric.

    NaN comparisons are false in Python, so without an explicit gate a NaN-
    filled application can oracle-verify as PASS. The schema rejects these
    values at validation time; this second check is the oracle seam for
    objects mutated after construction or produced by another implementation.
    """


def _finite_errors(payapp: PayApplication, ctx: ContractContext) -> list[str]:
    bad: list[str] = []

    def check(path: str, value) -> None:
        try:
            ok = math.isfinite(value)
        except TypeError:
            ok = False
        if not ok:
            bad.append(path)

    for i, line in enumerate(payapp.lines):
        for field in ("contract_amount", "percent_complete", "this_period",
                      "cumulative", "balance"):
            check(f"payapp.lines[{i}].{field}", getattr(line, field))
    for field in ("completed_stored", "less_retainage", "prior_payments",
                  "current_due"):
        check(f"payapp.{field}", getattr(payapp, field))
    for field in ("contract_sum", "retainage_pct", "waiver_amount",
                  "difficulty"):
        check(f"ctx.{field}", getattr(ctx, field))
    for key, value in ctx.prior_cumulative.items():
        check(f"ctx.prior_cumulative[{key!r}]", value)
    for i, co in enumerate(ctx.change_orders):
        check(f"ctx.change_orders[{i}].approved_amount", co.approved_amount)
        check(f"ctx.change_orders[{i}].applied_amount", co.applied_amount)
    if ctx.prior_payment_certified is not None:
        check("ctx.prior_payment_certified", ctx.prior_payment_certified)
    return bad


def require_finite_input(payapp: PayApplication, ctx: ContractContext) -> None:
    bad = _finite_errors(payapp, ctx)
    if bad:
        raise NonFiniteInputError(
            "non-finite numeric input at " + ", ".join(bad[:8])
            + (f" and {len(bad) - 8} more" if len(bad) > 8 else ""))


def retainage_due(completed_stored: float, retainage_pct: float,
                  rounding: str = "float") -> float:
    """`completed_stored x retainage_pct` to the cent.

    "float" (benchmark v0.2 / v0.3): Python `round` on the binary-float
    product. On a product that is exactly a half cent in decimal the binary
    product can sit a hair below the tie, and the result is then a cent
    under what the printed figures give. "decimal" (v0.4 on): the exact
    decimal product of the two printed figures, rounded half-up. `repr` of a
    float is its shortest round-tripping decimal, which is the printed
    figure for values stored at cent (money) or basis-point (rate) precision.
    """
    if rounding == "float":
        return round(completed_stored * retainage_pct, 2)
    if rounding == "decimal":
        prod = Decimal(repr(completed_stored)) * Decimal(repr(retainage_pct))
        return float(prod.quantize(_CENT, ROUND_HALF_UP))
    raise ValueError(f"unknown rounding rule {rounding!r}")


def verify(payapp: PayApplication, ctx: ContractContext,
           rounding: str = "float") -> Verdict:
    """`rounding` is the retainage rounding rule (`retainage_due`). The
    default is the v0.2 / v0.3 rule; pass `version.task_rounding(task)`, or
    call `verify_task`, for a task of any version. Non-finite numeric input
    is invalid input, not a PASS: it raises `NonFiniteInputError` before any
    arithmetic comparison can fail closed by accident."""
    require_finite_input(payapp, ctx)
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
                            f"this-period {_money(line.this_period)}, cumulative {_money(line.cumulative)}, prior {_money(prior)}",
                            f"this-period {_money(exp_this)}",
                            f"G703 line {i+1}",
                            f"restate this-period as {_money(exp_this)}"))
        exp_bal = round(line.contract_amount - line.cumulative, 2)
        if abs(line.balance - exp_bal) > 0.005:
            out.append(_exc(ExceptionType.MATH_ERROR, line.description,
                            f"balance {_money(line.balance)}",
                            f"balance {_money(exp_bal)}",
                            f"G703 line {i+1}",
                            f"restate balance as {_money(exp_bal)}"))
        if line.cumulative > line.contract_amount + 0.005:
            out.append(_exc(ExceptionType.OVERPAYMENT, line.description,
                            f"cumulative {_money(line.cumulative)} > contract {_money(line.contract_amount)}",
                            f"cumulative <= {_money(line.contract_amount)}",
                            f"G703 line {i+1}",
                            "reduce cumulative to the contract amount"))
        if line.percent_complete > 1.0 + 1e-9:
            out.append(_exc(ExceptionType.PERCENT_OVERSTATED, line.description,
                            f"% complete {line.percent_complete:.3f}",
                            "<= 1.0", f"G703 line {i+1}",
                            "cap percent complete at 100%"))

    if abs(sums["contract"] - ctx.contract_sum) > 0.005:
        out.append(_exc(ExceptionType.TOTAL_MISMATCH, "G702 (1)",
                        f"sum of SOV {_money(sums['contract'])} vs contract {_money(ctx.contract_sum)}",
                        f"sum = {_money(ctx.contract_sum)}", "G702 / G703",
                        "tie the contract sum to the schedule of values"))
    if abs(sums["cumulative"] - payapp.completed_stored) > 0.005:
        out.append(_exc(ExceptionType.TOTAL_MISMATCH, "G702 (2)",
                        f"sum of cumulative {_money(sums['cumulative'])} vs completed+stored {_money(payapp.completed_stored)}",
                        f"completed+stored = {_money(sums['cumulative'])}", "G702 / G703",
                        "tie completed+stored to the SOV cumulative"))

    exp_ret = retainage_due(payapp.completed_stored, ctx.retainage_pct,
                            rounding)
    if abs(payapp.less_retainage - exp_ret) > 0.005:
        out.append(_exc(ExceptionType.RETAINAGE_ERROR, "G702 (4)",
                        f"less retainage {_money(payapp.less_retainage)}",
                        f"less retainage {_money(exp_ret)}",
                        f"G702 / {ctx.retainage_pct:.0%} retainage",
                        f"restate retainage as {_money(exp_ret)}"))

    exp_due = round(payapp.completed_stored - payapp.less_retainage -
                    payapp.prior_payments, 2)
    if abs(payapp.current_due - exp_due) > 0.005:
        out.append(_exc(ExceptionType.PRIOR_PAYMENT_ERROR, "G702 (8)",
                        f"current due {_money(payapp.current_due)}",
                        f"current due {_money(exp_due)}", "G702 (8)",
                        f"restate current due as {_money(exp_due)}"))

    for co in ctx.change_orders:
        if co.applied_amount > co.approved_amount + 0.005:
            out.append(_exc(ExceptionType.CO_EXCEEDED, f"CO {co.number}",
                            f"applied {_money(co.applied_amount)} > approved {_money(co.approved_amount)}",
                            f"applied <= {_money(co.approved_amount)}",
                            f"CO {co.number}", "cap applied to the approved entitlement"))

    seen_desc: dict[str, list[SOVLine]] = {}
    for line in payapp.lines:
        seen_desc.setdefault(line.description, []).append(line)
    for desc, dupes in seen_desc.items():
        if len(dupes) > 1:
            amts = {round(ln.contract_amount, 2) for ln in dupes}
            amounts = " ".join(f"{_money(a)}" for a in sorted(amts))
            out.append(_exc(ExceptionType.DOUBLE_COUNT, desc,
                            f"listed {len(dupes)}x at {amounts}",
                            "listed once", "G703",
                            "remove the duplicated line"))

    if payapp.current_due > ctx.waiver_amount + 0.005:
        out.append(_exc(ExceptionType.WAIVER_MISSING, "waivers",
                        f"requested {_money(payapp.current_due)} > waiver coverage {_money(ctx.waiver_amount)}",
                        f"waiver coverage >= {_money(payapp.current_due)}",
                        "waiver packet", "obtain waiver covering the requested amount"))

    return Verdict(verdict="PASS" if not out else "FLAG", exceptions=out)


def verify_task(task) -> Verdict:
    """The oracle under the rounding rule of the task's benchmark version."""
    from .version import task_rounding
    return verify(task.payapp, task.context, task_rounding(task))


def regold(tasks: list, mismatched: list | None = None) -> int:
    """Replace each task's stored `expected` with a fresh `verify()` verdict
    and return how many stored verdicts were stale.

    Benchmark v0.1 stored gold money with `:g` (six significant digits), so
    most stored corrected figures rejected the true cent-exact value. Scoring
    paths call this so a v0.1 file is scored against v0.2 gold.

    Only the free-text figures may change. If the oracle disagrees with the
    stored gold on the exception *types* the task is not re-labelled: that is
    raised, or - when a `mismatched` list is passed - the task keeps its
    stored gold and its id is appended to the list for the caller to report.
    """
    stale = 0
    for t in tasks:
        fresh = verify_task(t)
        if fresh != t.expected:
            if sorted(e.type.value for e in fresh.exceptions) != \
                    sorted(e.type.value for e in t.expected.exceptions):
                if mismatched is None:
                    raise ValueError(
                        f"{t.task_id}: stored exception types disagree with "
                        "the oracle; refusing to re-label")
                mismatched.append(t.task_id)
                continue
            t.expected = fresh
            stale += 1
    return stale


def types_of(verdict: Verdict) -> set[ExceptionType]:
    return {e.type for e in verdict.exceptions}


def oracle_gate(payapp: PayApplication, ctx: ContractContext,
                injected: set[ExceptionType], rounding: str = "float") -> bool:
    return types_of(verify(payapp, ctx, rounding)) == injected
