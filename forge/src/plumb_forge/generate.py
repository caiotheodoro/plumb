"""Seeded pay-app generator with exception injection + oracle gate.

Builds a valid pay application from a schedule of values, injects N
exceptions, renders the G702/G703 to an image, and emits a Task with a
contamination signature. See CONTRACTS.md §3–§5.
"""

from __future__ import annotations

import hashlib
import io
import json
import random

from PIL import Image, ImageDraw, ImageFont

from .schema import (
    ChangeOrder,
    ContractContext,
    ExceptionType,
    PayApplication,
    SOVLine,
    Task,
)
from .verify import oracle_gate, verify

WORK = ["Concrete - Foundation", "Structural Steel", "Masonry", "Roofing",
        "Electrical", "Speculaing", "HVAC", "Drywall", "Paint", "Landscaping"]
ALL = list(ExceptionType)


def _valid_app(rng: random.Random) -> tuple[PayApplication, ContractContext]:
    n_lines = rng.randint(4, 8)
    lines: list[SOVLine] = []
    descriptions = rng.sample(WORK, n_lines)
    contract_sum = 0.0
    prior_total = 0.0
    prior_cumulative: dict[str, float] = {}
    for desc in descriptions:
        contract = round(rng.uniform(20_000, 400_000), 2)
        contract_sum += contract
        done = rng.uniform(0.15, 0.9)
        prior = round(contract * done * rng.uniform(0.7, 0.95), 2)
        cumulative = round(contract * done, 2)
        prior_cumulative[desc] = prior
        prior_total += prior
        lines.append(SOVLine(
            description=desc, contract_amount=contract,
            percent_complete=round(done, 3),
            this_period=round(cumulative - prior, 2),
            cumulative=cumulative,
            balance=round(contract - cumulative, 2),
        ))
    retainage_pct = rng.choice([0.05, 0.10, 0.0])
    completed = round(sum(l.cumulative for l in lines), 2)
    less_ret = round(completed * retainage_pct, 2)
    prior_payments = round(prior_total * rng.uniform(0.9, 1.0), 2)
    due = round(completed - less_ret - prior_payments, 2)
    co = ChangeOrder(number="CO-001", approved_amount=round(rng.uniform(5_000, 40_000), 2),
                     applied_amount=0.0)
    ctx = ContractContext(contract_sum=round(contract_sum, 2),
                          retainage_pct=retainage_pct,
                          prior_cumulative=prior_cumulative,
                          change_orders=[co], waiver_amount=due)
    payapp = PayApplication(lines=lines, completed_stored=completed,
                            less_retainage=less_ret, prior_payments=prior_payments,
                            current_due=due)
    return payapp, ctx


def generate_pair(rng: random.Random, injections: list[ExceptionType] | None = None,
                  difficulty: float = 0.5):
    if injections is None:
        injections = []
    payapp, ctx = _valid_app(rng)
    inj = set(injections)

    if ExceptionType.MATH_ERROR in inj and payapp.lines:
        line = payapp.lines[0]
        line.this_period = round(line.this_period + 500, 2)
    if ExceptionType.OVERPAYMENT in inj and payapp.lines:
        line = payapp.lines[-1]
        line.cumulative = round(line.contract_amount * 1.1, 2)
        line.this_period = round(line.cumulative - ctx.prior_cumulative[line.description], 2)
        line.balance = round(line.contract_amount - line.cumulative, 2)
    if ExceptionType.PERCENT_OVERSTATED in inj and payapp.lines:
        payapp.lines[0].percent_complete = 1.05
    if ExceptionType.DOUBLE_COUNT in inj and payapp.lines:
        dup = payapp.lines[0].model_copy()
        payapp.lines.append(dup)
        ctx.contract_sum = round(ctx.contract_sum + dup.contract_amount, 2)
    if ExceptionType.CO_EXCEEDED in inj:
        ctx.change_orders[0].applied_amount = round(ctx.change_orders[0].approved_amount * 1.2, 2)

    # Recompute G702 summary fields consistently (order matters).
    completed = round(sum(l.cumulative for l in payapp.lines), 2)
    if ExceptionType.TOTAL_MISMATCH in inj:
        completed = round(completed + 1000, 2)
    payapp.completed_stored = completed
    less_ret = round(completed * ctx.retainage_pct, 2)
    if ExceptionType.RETAINAGE_ERROR in inj:
        less_ret = round(less_ret + 500, 2)
    payapp.less_retainage = less_ret
    due = round(completed - less_ret - payapp.prior_payments, 2)
    if ExceptionType.PRIOR_PAYMENT_ERROR in inj:
        due = round(due + 750, 2)
    payapp.current_due = due

    if ExceptionType.WAIVER_MISSING in inj:
        ctx.waiver_amount = round(due * 0.5, 2)
    else:
        ctx.waiver_amount = due

    return payapp, ctx, inj


def task(rng: random.Random, seed: int, n_exceptions: int = 1,
         difficulty: float = 0.5, max_tries: int = 12) -> Task:
    for _ in range(max_tries):
        inj = [ExceptionType(rng.choice(ALL)) for _ in range(n_exceptions)]
        payapp, ctx, injected = generate_pair(rng, inj, difficulty)
        if oracle_gate(payapp, ctx, injected):
            img = render_app(payapp, ctx)
            return Task(
                task_id=f"pay-{seed}-{rng.randint(0, 10**9):09d}",
                seed=seed, payapp=payapp, context=ctx,
                image_payapp_sha256=hashlib.sha256(img).hexdigest(),
                expected=verify(payapp, ctx),
                signature=signature(payapp, ctx),
            )
    raise RuntimeError(f"oracle gate failed n_exceptions={n_exceptions}")


def signature(payapp: PayApplication, ctx: ContractContext) -> str:
    data = {"payapp": payapp.model_dump(mode="json"),
            "ctx": ctx.model_dump(mode="json")}
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def render_app(payapp: PayApplication, ctx: ContractContext) -> bytes:
    img = Image.new("RGB", (760, 900), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=14)
    y = 20
    d.text((20, y), "APPLICATION AND CERTIFICATION FOR PAYMENT (G702)", fill="black", font=font); y += 24
    d.text((20, y), f"1. Original contract sum: {ctx.contract_sum:g}", fill="black", font=small); y += 18
    d.text((20, y), f"2. Total completed + stored: {payapp.completed_stored:g}", fill="black", font=small); y += 18
    d.text((20, y), f"4. Less retainage: {payapp.less_retainage:g}", fill="black", font=small); y += 18
    d.text((20, y), f"6. Less prior payments: {payapp.prior_payments:g}", fill="black", font=small); y += 18
    d.text((20, y), f"8. Current payment due: {payapp.current_due:g}", fill="black", font=small); y += 26
    d.text((20, y), "SCHEDULE OF VALUES (G703)", fill="black", font=font); y += 22
    for i, l in enumerate(payapp.lines):
        d.text((20, y),
               f"{l.description[:22]:22s} {l.contract_amount:10g} {l.percent_complete:6.3f} "
               f"{l.this_period:10g} {l.cumulative:10g} {l.balance:10g}",
               fill="black", font=small)
        y += 16
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()