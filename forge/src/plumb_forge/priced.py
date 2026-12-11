"""Dollar misstatement sizes for gold exceptions.

The formulas mirror `verify()` exactly and use task fields rather than parsed
text.  They measure the generator's injection sizes; they are not real-world
loss estimates.
"""

from __future__ import annotations

from decimal import Decimal

from .schema import ExceptionType as T
from .score import missed_exceptions
from .verify import retainage_due
from .version import task_rounding


def _d(x: float) -> Decimal:
    return Decimal(str(x)).quantize(Decimal("0.01"))


def _copies(pa, description: str):
    return [line for line in pa.lines if line.description == description]


def _line_for_exception(task, e):
    pa = task.payapp
    copies = _copies(pa, e.line)
    if len(copies) == 1:
        return copies[0]
    if not copies:
        raise ValueError(f"exception line {e.line!r} not present")
    if e.type is T.OVERPAYMENT:
        for line in copies:
            if line.cumulative > line.contract_amount + 0.005:
                return line
    if e.type is T.MATH_ERROR:
        def err(line):
            prior = task.context.prior_cumulative.get(line.description, 0.0)
            if e.observed.startswith("this-period"):
                return abs(line.this_period - (line.cumulative - prior))
            return abs(line.balance - (line.contract_amount - line.cumulative))
        return max(copies, key=err)
    if e.type is T.DOUBLE_COUNT:
        # The duplicate inserted by the generator is the pristine copy. When
        # another injection landed on the original, the pristine copy has the
        # lower cumulative; identical copies are indistinguishable and either
        # yields the same price.
        return min(copies, key=lambda line: line.cumulative)
    return copies[0]


def misstatement_usd(task, e) -> Decimal:
    """Dollar size of one expected exception, excluding waiver exposure."""
    pa, ctx = task.payapp, task.context
    if e.type is T.PERCENT_OVERSTATED:
        return Decimal("0")
    if e.type in (T.MATH_ERROR, T.OVERPAYMENT, T.DOUBLE_COUNT):
        line = _line_for_exception(task, e)
        if e.type is T.OVERPAYMENT:
            return _d(line.cumulative - line.contract_amount)
        if e.type is T.DOUBLE_COUNT:
            return _d(line.cumulative)
        prior = ctx.prior_cumulative.get(line.description, 0.0)
        if e.observed.startswith("this-period"):
            return abs(_d(line.this_period) - _d(line.cumulative - prior))
        return abs(_d(line.balance) - _d(line.contract_amount - line.cumulative))
    if e.type is T.TOTAL_MISMATCH:
        if e.line == "G702 (1)":
            return abs(_d(sum(line.contract_amount for line in pa.lines)) - _d(ctx.contract_sum))
        return abs(_d(sum(line.cumulative for line in pa.lines)) - _d(pa.completed_stored))
    if e.type is T.RETAINAGE_ERROR:
        due = retainage_due(pa.completed_stored, ctx.retainage_pct, task_rounding(task))
        return abs(_d(pa.less_retainage) - _d(due))
    if e.type is T.PRIOR_PAYMENT_ERROR:
        return abs(_d(pa.current_due) - _d(pa.completed_stored - pa.less_retainage - pa.prior_payments))
    if e.type is T.CO_EXCEEDED:
        co = next(c for c in ctx.change_orders if f"CO {c.number}" == e.line)
        return _d(co.applied_amount - co.approved_amount)
    if e.type is T.WAIVER_MISSING:
        return _d(pa.current_due - ctx.waiver_amount)
    raise ValueError(e.type)


def priced_totals(task, verdict) -> tuple[Decimal, Decimal]:
    """Aggregate missed-dollar loss and waiver exposure for one verdict.

    The first value excludes `WAIVER_MISSING`; the second is lien exposure
    only. Keeping this aggregation beside the primitive prevents tests and
    report writers from re-implementing the separation with divergent rules.
    """
    missed = missed_exceptions(task.expected, verdict)
    loss = sum(
        (misstatement_usd(task, e) for e in missed if e.type is not T.WAIVER_MISSING),
        Decimal("0"),
    )
    unwaived = sum(
        (misstatement_usd(task, e) for e in missed if e.type is T.WAIVER_MISSING),
        Decimal("0"),
    )
    return loss, unwaived
