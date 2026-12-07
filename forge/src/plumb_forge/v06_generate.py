"""v0.6 scan-multidoc task generation.

v0.6 inherits the v0.3 random-position and v0.5 narrow-cue streams, changes
the percent class to material inconsistency in either direction, carries
prior-payment evidence explicitly, renders five pages, and records the layout
stream and nuisance metadata needed by the audit.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from .generate import _positions, _valid_app, signature
from .generate import _cue_context
from .schema import ExceptionType, PayApplication, ContractContext, Task
from .verify import retainage_due
from .version import NARROW_CUE_TWIN_VERSION
from .v06_oracle import oracle_gate_v06, verify_v06
from .v06_render import render_packet, RenderedPacket, legibility_check

CENT = 0.01
V06_INJECTABLE = [
    ExceptionType.MATH_ERROR,
    ExceptionType.OVERPAYMENT,
    ExceptionType.CO_EXCEEDED,
    ExceptionType.TOTAL_MISMATCH,
    ExceptionType.RETAINAGE_ERROR,
    ExceptionType.PRIOR_PAYMENT_ERROR,
    ExceptionType.WAIVER_MISSING,
    ExceptionType.DOUBLE_COUNT,
    ExceptionType.PERCENT_INCONSISTENT,
]


@dataclass
class V06Generated:
    task: Task
    rendered: RenderedPacket
    meta: dict


def q3(v: float) -> float:
    return float(Decimal(str(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def make_valid_v06_base(rng: random.Random, difficulty: float) -> tuple[PayApplication, ContractContext]:
    """Build a valid application and repair percent/prior-evidence semantics."""
    payapp, ctx = _valid_app(rng, difficulty)
    # v0.6 percent consistency is evidential, not a cap. Printed percent is
    # the cent-exact cumulative/contract ratio rounded to the rendered three
    # decimals; boundary equality at tolerance is not an exception.
    for line in payapp.lines:
        if line.contract_amount:
            line.percent_complete = q3(Decimal(str(line.cumulative)) / Decimal(str(line.contract_amount)))
    # The prior-payment certificate is evidence in its own right. In a clean
    # form the claimed amount is exactly the certified total.
    ctx.prior_payment_certified = payapp.prior_payments
    return payapp, ctx


def inject_v06(payapp: PayApplication, ctx: ContractContext,
               injections: list[ExceptionType], difficulty: float,
               position_rng: random.Random, cue_rng: random.Random) -> tuple[set[ExceptionType], tuple[int, int, int, int, int]]:
    """Inject the frozen v0.6 exception set and keep non-target rules clean."""
    inj = set(injections)
    pristine = [line.model_copy() for line in payapp.lines]
    i_math, i_over, i_pct, i_dup, at_dup = _positions(position_rng, len(payapp.lines))

    if ExceptionType.MATH_ERROR in inj:
        line = payapp.lines[i_math]
        line.this_period = round(line.this_period + (CENT if difficulty >= 0.6 else 500.0), 2)

    if ExceptionType.OVERPAYMENT in inj:
        line = payapp.lines[i_over]
        line.cumulative = round(line.contract_amount * 1.1, 2)
        prior = ctx.prior_cumulative[line.description]
        # Keep all non-target arithmetic and percent checks internally
        # consistent; OVERPAYMENT alone must be the oracle type.
        line.this_period = round(line.cumulative - prior, 2)
        line.balance = round(line.contract_amount - line.cumulative, 2)
        line.percent_complete = q3(Decimal(str(line.cumulative)) / Decimal(str(line.contract_amount)))

    if ExceptionType.PERCENT_INCONSISTENT in inj:
        line = payapp.lines[i_pct]
        direction = -1 if difficulty >= 0.6 else 1
        delta = 0.001 if difficulty >= 0.6 else 0.01
        line.percent_complete = round(line.percent_complete + direction * delta, 3)
        if line.percent_complete < 0:
            line.percent_complete = round(line.percent_complete + 2 * delta, 3)

    if ExceptionType.DOUBLE_COUNT in inj:
        dup = pristine[i_dup].model_copy()
        payapp.lines.insert(at_dup, dup)
        ctx.contract_sum = round(ctx.contract_sum + dup.contract_amount, 2)

    # Recompute the summary consistently before targeted summary mutations.
    completed = round(sum(line.cumulative for line in payapp.lines), 2)
    if ExceptionType.TOTAL_MISMATCH in inj:
        completed = round(completed + (CENT if difficulty >= 0.6 else 1000.0), 2)
    payapp.completed_stored = completed

    less_ret = retainage_due(completed, ctx.retainage_pct, "decimal")
    if ExceptionType.RETAINAGE_ERROR in inj:
        less_ret = round(less_ret + (CENT if difficulty >= 0.6 else 500.0), 2)
    payapp.less_retainage = less_ret

    # PRIOR_PAYMENT_ERROR in v0.6 is evidentiary: the claimed payment is not
    # supported by the certificate. The summary arithmetic itself is then
    # correct, isolating the cross-document check.
    if ExceptionType.PRIOR_PAYMENT_ERROR in inj:
        delta = CENT if difficulty >= 0.6 else 750.0
        payapp.prior_payments = round(payapp.prior_payments + delta, 2)
    due = round(payapp.completed_stored - payapp.less_retainage - payapp.prior_payments, 2)
    payapp.current_due = due

    # Narrow-band v0.5 cues make change-order and waiver magnitudes close on
    # both sides of the evidentiary boundary. The cue stream is consumed the
    # same way regardless of the injection set.
    _cue_context(cue_rng, ctx, payapp.current_due, inj, difficulty,
                 NARROW_CUE_TWIN_VERSION)
    return inj, (i_math, i_over, i_pct, i_dup, at_dup)


def generation_meta(payapp: PayApplication, ctx: ContractContext,
                    inj: set[ExceptionType], difficulty: float,
                    layout_rng: random.Random) -> dict:
    cents_pairs = []
    values = [payapp.completed_stored, payapp.less_retainage,
              payapp.prior_payments, payapp.current_due, ctx.waiver_amount]
    for v in values:
        cents = int(round((abs(v) * 100) % 100))
        cents_pairs.append(f"{cents:02d}")
    ratio = payapp.prior_payments / payapp.completed_stored if payapp.completed_stored else 0.0
    return {
        "injected_types": sorted(x.value for x in inj),
        "difficulty": difficulty,
        "application_size": ctx.contract_sum,
        "line_count": len(payapp.lines),
        "change_order_count": len(ctx.change_orders),
        "state": ctx.state,
        "template_id": "scan-multidoc-v06-fixed-grid",
        "waiver_present": ctx.waiver_amount > 0,
        "prior_payment_ratio": ratio,
        "cents_digit_pair": "".join(x[0] for x in cents_pairs),
        "current_due": payapp.current_due,
        "waiver_amount": ctx.waiver_amount,
    }


def task_v06(rng: random.Random, seed: int,
             position_rng: random.Random, position_seed: int,
             cue_rng: random.Random, cue_seed: int,
             layout_rng: random.Random, layout_seed: int,
             n_exceptions: int, difficulty: float,
             partition: str = "benchmark", max_tries: int = 40,
             legibility: bool = False) -> V06Generated:
    """Generate one oracle-accepted v0.6 task.

    ``legibility`` is optional because the audit frame is an oracle/leak frame
    and storing or OCR-decoding 100,000 audit pages is a separate resource
    decision. The registered model frame always runs the gate. When enabled a
    page failing the quantitative gate is regenerated within the same frozen
    retry budget.
    """
    for attempt in range(max_tries):
        injections = [rng.choice(V06_INJECTABLE) for _ in range(n_exceptions)]
        payapp, ctx = make_valid_v06_base(rng, difficulty)
        inj, positions = inject_v06(payapp, ctx, injections, difficulty, position_rng, cue_rng)
        if not oracle_gate_v06(payapp, ctx, inj):
            continue
        sig = signature(payapp, ctx)
        task_id = f"pay-v06-{seed}-{rng.randint(0, 10**9):09d}"
        probe = Task(task_id=task_id, seed=seed, payapp=payapp, context=ctx,
                     image_payapp_sha256="", expected=verify_v06(payapp, ctx).verdict,
                     signature=sig, difficulty=difficulty, partition=partition,
                     benchmark_version="0.6", position_seed=position_seed,
                     cue_seed=cue_seed, layout_seed=layout_seed)
        rendered = render_packet(probe)
        combined = hashlib.sha256("".join(rendered.raw_sha256).encode()).hexdigest()
        probe.image_payapp_sha256 = combined
        if legibility:
            leg = legibility_check(probe, rendered)
            if not leg["ok"]:
                continue
        else:
            leg = None
        meta = generation_meta(payapp, ctx, inj, difficulty, layout_rng)
        meta["injection_positions"] = {"math": positions[0], "overpayment": positions[1], "percent": positions[2], "double_source": positions[3], "double_insertion": positions[4]}
        meta["first_line_position_bucket"] = str(positions[0] % 3)
        meta.update({"attempt": attempt + 1, "page_image_sha256": rendered.raw_sha256,
                     "combined_image_sha256": combined,
                     "legibility": leg if leg is not None else "not_run_on_structured_audit_frame"})
        return V06Generated(probe, rendered, meta)
    raise RuntimeError("v0.6 oracle/legibility gate failed within frozen retry budget")


def generate_v06_tasks(seed: int, position_seed: int, cue_seed: int, layout_seed: int,
                       n: int = 1000, partition: str = "benchmark",
                       legibility: bool = False) -> tuple[list[Task], list[dict], list[RenderedPacket] | None]:
    """Generate a seed frame. Rendered packets are returned only for small
    model/design frames; audit callers discard them after hashing."""
    rng = random.Random(seed)
    prng = random.Random(position_seed)
    crng = random.Random(cue_seed)
    lrng = random.Random(layout_seed)
    out: list[Task] = []
    metas: list[dict] = []
    rendered: list[RenderedPacket] | None = [] if n <= 100 else None
    for _ in range(n):
        g = task_v06(rng, seed, prng, position_seed, crng, cue_seed,
                     lrng, layout_seed,
                     n_exceptions=rng.choice([0, 1, 1, 2]),
                     difficulty=round(rng.random(), 2), partition=partition,
                     legibility=legibility)
        g.task.partition = partition
        out.append(g.task)
        metas.append(g.meta)
        if rendered is not None:
            rendered.append(g.rendered)
    return out, metas, rendered


def task_digest(task: Task) -> str:
    return hashlib.sha256(json.dumps(task.model_dump(mode="json"), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def tasks_digest(tasks: list[Task]) -> str:
    return hashlib.sha256("".join(task_digest(t) for t in tasks).encode()).hexdigest()
