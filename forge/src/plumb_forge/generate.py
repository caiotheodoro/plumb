"""Seeded pay-app generator with exception injection + oracle gate.

Builds a valid pay application from a schedule of values, injects N
exceptions, renders the G702/G703 to an image, and emits a Task with a
contamination signature. See CONTRACTS.md §3–§5.

Difficulty (CONTRACTS.md §4) steers generation: decoy lines, near-miss
values (off-by-one cents, borderline % complete), and OCR/scan noise +
hand-stamp overlays in the rendered image. All augmentation is deterministic
given the structured pay-app (seeded from its signature), so re-rendering
from the stored fields reproduces byte-identical images.
"""

from __future__ import annotations

import hashlib
import io
import json
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import rules
from .schema import (
    ChangeOrder,
    ContractContext,
    ExceptionType,
    PayApplication,
    SOVLine,
    Task,
)
from .verify import oracle_gate, retainage_due, verify
from .version import (
    CUE_TWIN_VERSION,
    NARROW_CUE_TWIN_VERSION,
    POSITION_TWIN_VERSION,
    TRADE_NAME_FIX_VERSION,
)

WORK = ["Concrete - Foundation", "Structural Steel", "Masonry", "Roofing",
        "Electrical", "Speculaing", "HVAC", "Drywall", "Paint", "Landscaping",
        "Plumbing", "Fire Protection", "Sitework", "Demolition", "Millwork",
        "Glass & Glazing", "Elevator", "Insulation", "Tile", "Door Frames"]
# v0.2-v0.6 keep WORK byte-for-byte because published payloads and digests
# depend on the historical misspelling. v0.7 substitutes one real trade name
# at the same list position; random.sample draws positions, so every draw is
# unchanged and only the emitted text changes when index 5 is selected.
WORK_V07 = WORK[:5] + ["Specialties"] + WORK[6:]
# Historical v0.2-v0.5 injection set. PERCENT_INCONSISTENT belongs only to
# the v0.6 scan-multidoc taxonomy; adding it here would change the historical
# draw sequence and benchmark digests.
ALL = [x for x in ExceptionType if x != ExceptionType.PERCENT_INCONSISTENT]

# Large injected deltas (high-difficulty uses near-miss instead).
BIG_DELTA = {
    ExceptionType.MATH_ERROR: 500.0,
    ExceptionType.OVERPAYMENT: 1.1,          # x multiplier
    ExceptionType.CO_EXCEEDED: 1.2,          # x multiplier
    ExceptionType.TOTAL_MISMATCH: 1000.0,
    ExceptionType.RETAINAGE_ERROR: 500.0,
    ExceptionType.PRIOR_PAYMENT_ERROR: 750.0,
}
CENT = 0.01  # near-miss delta (off-by-one cent), still > 0.005 oracle tolerance


def _valid_app(rng: random.Random, difficulty: float, n_lines: int | None = None,
               n_decoy: int | None = None, state: str | None = None,
               vocab: list[str] = WORK) -> tuple[PayApplication, ContractContext]:
    # Optional curriculum overrides (default None keeps the historical random
    # behavior exactly — the CONTRACTS.md §3 contract is unchanged).
    n_lines = rng.randint(4, 8) if n_lines is None else max(4, min(8, int(n_lines)))
    n_decoy = rng.randint(0, round(difficulty * 3)) if n_decoy is None else max(0, int(n_decoy))
    lines: list[SOVLine] = []
    descriptions = rng.sample(vocab, n_lines + n_decoy)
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
    state_rule = rules.get(state) if state is not None else rules.get(rng.choice(rules.states()))
    overall_done = sum(line.cumulative for line in lines) / contract_sum if contract_sum else 0.0
    retainage_pct = rules.effective_retainage_pct(state_rule, overall_done)
    completed = round(sum(line.cumulative for line in lines), 2)
    less_ret = round(completed * retainage_pct, 2)
    prior_payments = round(prior_total * rng.uniform(0.9, 1.0), 2)
    due = round(completed - less_ret - prior_payments, 2)
    co = ChangeOrder(number="CO-001", approved_amount=round(rng.uniform(5_000, 40_000), 2),
                     applied_amount=0.0)
    ctx = ContractContext(contract_sum=round(contract_sum, 2),
                          retainage_pct=retainage_pct,
                          prior_cumulative=prior_cumulative,
                          change_orders=[co], waiver_amount=due,
                          state=state_rule.state, difficulty=difficulty)
    payapp = PayApplication(lines=lines, completed_stored=completed,
                            less_retainage=less_ret, prior_payments=prior_payments,
                            current_due=due)
    return payapp, ctx


def _positions(position_rng: random.Random | None, n: int) -> tuple[int, int, int, int, int]:
    """(math, overpayment, percent, dup source, dup insertion) line indices.

    Fixed mode (`position_rng is None`, benchmark v0.2): first, last, first,
    first, append. Random mode (v0.3): five draws from `position_rng`, always
    all five whatever is injected, so the position stream does not depend on
    the injection set. MATH_ERROR and OVERPAYMENT land on different lines
    because the overpayment injection rewrites `this_period`.
    """
    if position_rng is None:
        return 0, n - 1, 0, 0, n
    i_math, i_over = position_rng.sample(range(n), 2)
    return (i_math, i_over, position_rng.randrange(n),
            position_rng.randrange(n), position_rng.randrange(n + 1))


def generate_pair(rng: random.Random, injections: list[ExceptionType] | None = None,
                  difficulty: float = 0.5, n_lines: int | None = None,
                  n_decoy: int | None = None, state: str | None = None,
                  position_rng: random.Random | None = None,
                  cue_rng: random.Random | None = None,
                  cue_version: str = CUE_TWIN_VERSION):
    """`position_rng` selects the position mode; it never touches `rng`, so
    the main draw sequence is the same in both modes. `cue_rng` selects the
    v0.4 cue mode (`_cue_context`) and decimal retainage rounding; it does
    not touch `rng` or `position_rng` either."""
    if injections is None:
        injections = []
    vocab = (WORK_V07 if cue_rng is not None and cue_version == TRADE_NAME_FIX_VERSION
             else WORK)
    payapp, ctx = _valid_app(rng, difficulty, n_lines=n_lines, n_decoy=n_decoy,
                             state=state, vocab=vocab)
    inj = set(injections)
    pristine = [line.model_copy() for line in payapp.lines]
    i_math, i_over, i_pct, i_dup, at_dup = _positions(position_rng, len(payapp.lines))

    if ExceptionType.MATH_ERROR in inj and payapp.lines:
        line = payapp.lines[i_math]
        delta = CENT if difficulty >= 0.6 else BIG_DELTA[ExceptionType.MATH_ERROR]
        line.this_period = round(line.this_period + delta, 2)
    if ExceptionType.OVERPAYMENT in inj and payapp.lines:
        line = payapp.lines[i_over]
        line.cumulative = round(line.contract_amount * 1.1, 2)
        line.this_period = round(line.cumulative - ctx.prior_cumulative[line.description], 2)
        line.balance = round(line.contract_amount - line.cumulative, 2)
    if ExceptionType.PERCENT_OVERSTATED in inj and payapp.lines:
        payapp.lines[i_pct].percent_complete = 1.001 if difficulty >= 0.6 else 1.05
    if ExceptionType.DOUBLE_COUNT in inj and payapp.lines:
        dup = pristine[i_dup].model_copy()  # pristine: no injected error leaked into the dup
        payapp.lines.insert(at_dup, dup)
        ctx.contract_sum = round(ctx.contract_sum + dup.contract_amount, 2)
    if ExceptionType.CO_EXCEEDED in inj:
        ctx.change_orders[0].applied_amount = round(ctx.change_orders[0].approved_amount * 1.2, 2)

    # Recompute G702 summary fields consistently (order matters).
    completed = round(sum(line.cumulative for line in payapp.lines), 2)
    if ExceptionType.TOTAL_MISMATCH in inj:
        completed = round(completed + (CENT if difficulty >= 0.6 else 1000), 2)
    payapp.completed_stored = completed
    less_ret = retainage_due(completed, ctx.retainage_pct,
                             "float" if cue_rng is None else "decimal")
    if ExceptionType.RETAINAGE_ERROR in inj:
        less_ret = round(less_ret + (CENT if difficulty >= 0.6 else 500), 2)
    payapp.less_retainage = less_ret
    due = round(completed - less_ret - payapp.prior_payments, 2)
    if ExceptionType.PRIOR_PAYMENT_ERROR in inj:
        due = round(due + (CENT if difficulty >= 0.6 else 750), 2)
    payapp.current_due = due

    if ExceptionType.WAIVER_MISSING in inj:
        ctx.waiver_amount = round(due * 0.5, 2)
    else:
        ctx.waiver_amount = due
    if cue_rng is not None:
        _cue_context(cue_rng, ctx, due, inj, difficulty, cue_version)

    return payapp, ctx, inj


# Share of clean forms that sit exactly on a rule boundary in v0.4
# (applied == approved; waiver coverage == amount due).
CUE_BOUNDARY_RATE = 0.10
# Relative width of the gap between the two compared figures, per cue
# version: (clean applied floor, clean applied span, injected applied floor,
# injected applied span, clean waiver span above due, injected waiver floor,
# injected waiver span). v0.5 (docs/DECISIONS.md R15) narrows every band to
# 5% and makes the two sides of each rule symmetric around the boundary.
CUE_BANDS = {
    CUE_TWIN_VERSION: (0.70, 0.29, 1.01, 0.14, 0.25, 0.80, 0.19),
    NARROW_CUE_TWIN_VERSION: (0.95, 0.05, 1.00, 0.05, 0.05, 0.95, 0.05),
    TRADE_NAME_FIX_VERSION: (0.95, 0.05, 1.00, 0.05, 0.05, 0.95, 0.05),
}


def _cue_context(cue_rng: random.Random, ctx: ContractContext, due: float,
                 inj: set, difficulty: float,
                 cue_version: str = CUE_TWIN_VERSION) -> None:
    """Benchmark v0.4: rewrite the change orders and the waiver coverage so
    that their *presence* says nothing and only the comparison the rule
    makes does (docs/DECISIONS.md R13).

    v0.2 / v0.3: a clean form has `applied_amount == 0.0` and
    `waiver_amount == current_due`, so "applied is not zero" and "waiver is
    not the amount due" identify CO_EXCEEDED and WAIVER_MISSING with no
    comparison of magnitudes. Here every form has one or two change orders
    with a positive applied amount, and a waiver coverage that is above the
    amount due on a clean form (exactly equal on `CUE_BOUNDARY_RATE` of
    them) and below it on an injected one. At difficulty >= 0.6 the injected
    figure misses by one cent, like the other near-miss injections.

    The magnitudes are kept close on purpose: a clean applied amount is 70%
    to 99% of the approved one and an injected one 101% to 115%; a clean
    waiver is up to 25% above the amount due and an injected one 80% to 99%
    of it. A wider spread (first draft: 25%-99% against 102%-130%, and
    101%-160% against 30%-95%) let a threshold on the applied amount or on
    the waiver amount alone separate the classes (docs/DECISIONS.md R13).

    The draws are the same ten whatever is injected, so the cue stream
    does not depend on the injection set.

    `cue_version` "0.5" (R15) uses the same ten draws with the narrow bands
    of `CUE_BANDS`; an injected figure is forced at least one cent past the
    boundary and a clean one at most onto it, so rounding cannot move a
    form across the rule. A single-field signal cannot be removed entirely:
    a clean applied amount is below its approved amount and an injected one
    above, so the two classes cannot have the same distribution of both
    printed amounts; the gap width bounds how far they differ.
    """
    if cue_version not in CUE_BANDS:
        raise ValueError(f"unknown cue version {cue_version!r}")
    c_lo, c_span, i_lo, i_span, w_up, w_lo, w_span = CUE_BANDS[cue_version]
    narrow = cue_version != CUE_TWIN_VERSION
    u = [cue_rng.random() for _ in range(10)]
    first = ctx.change_orders[0]
    orders = [first]
    if u[0] < 0.5:
        orders.append(ChangeOrder(
            number="CO-002",
            approved_amount=round(2_000 + u[1] * 28_000, 2),
            applied_amount=0.0))
    for k, co in enumerate(orders):
        a, b = u[2 + 2 * k], u[3 + 2 * k]
        co.applied_amount = (co.approved_amount if a < CUE_BOUNDARY_RATE
                             else round(co.approved_amount * (c_lo + c_span * b), 2))
        if narrow:
            co.applied_amount = min(co.applied_amount, co.approved_amount)
    if ExceptionType.CO_EXCEEDED in inj:
        co = orders[int(u[6] * len(orders))]
        co.applied_amount = round(
            co.approved_amount + CENT if difficulty >= 0.6
            else co.approved_amount * (i_lo + i_span * u[7]), 2)
        if narrow:
            co.applied_amount = max(co.applied_amount,
                                    round(co.approved_amount + CENT, 2))
    ctx.change_orders = orders

    if ExceptionType.WAIVER_MISSING in inj:
        if due > 0:
            ctx.waiver_amount = round(
                due - CENT if difficulty >= 0.6
                else due * (w_lo + w_span * u[9]), 2)
            if narrow:
                ctx.waiver_amount = min(ctx.waiver_amount,
                                        round(due - CENT, 2))
        # due <= 0: keep the v0.3 value. It is not below `due`, the oracle
        # gate rejects the draw exactly as it does in v0.3, and the main
        # stream stays aligned with v0.3.
    elif u[8] >= CUE_BOUNDARY_RATE:
        ctx.waiver_amount = round(
            due + CENT + abs(due) * w_up * u[9], 2)


def task(rng: random.Random, seed: int, n_exceptions: int = 1,
         difficulty: float = 0.5, max_tries: int = 12,
         injections: list[ExceptionType] | None = None,
         n_lines: int | None = None, n_decoy: int | None = None,
         state: str | None = None,
         position_rng: random.Random | None = None,
         position_seed: int | None = None,
         cue_rng: random.Random | None = None,
         cue_seed: int | None = None,
         cue_version: str = CUE_TWIN_VERSION,
         render_image: bool = True) -> Task:
    """`position_rng` (with the `position_seed` it was built from) switches to
    random injection positions and stamps the task benchmark v0.3. Adding
    `cue_rng` / `cue_seed` switches to the cue mode and stamps the selected
    cue version (`0.4` by default; `0.5` narrow-band; `0.7` the v0.5 bands
    with the corrected trade vocabulary).

    `render_image=False` is for structured contamination audits only. Image
    rendering uses a separate deterministic RNG seeded from content and consumes
    no generator-stream randomness, so the pay-app/context draw sequence and
    signature are unchanged; the image hash field is then the empty-string
    sentinel and the object must not be published as a rendered benchmark row.
    """
    if (position_rng is None) != (position_seed is None):
        raise ValueError("pass position_rng and position_seed together")
    if (cue_rng is None) != (cue_seed is None):
        raise ValueError("pass cue_rng and cue_seed together")
    if cue_rng is not None and position_rng is None:
        raise ValueError("the v0.4 cue mode is defined on top of the v0.3 "
                         "position mode: pass position_rng as well")
    rounding = "float" if cue_rng is None else "decimal"
    version = (None if position_rng is None else
               POSITION_TWIN_VERSION if cue_rng is None else cue_version)
    if cue_version not in CUE_BANDS:
        raise ValueError(f"unknown cue version {cue_version!r}")
    for _ in range(max_tries):
        if injections is None:
            inj = [ExceptionType(rng.choice(ALL)) for _ in range(n_exceptions)]
        else:
            inj = list(injections)
        payapp, ctx, injected = generate_pair(rng, inj, difficulty,
                                              n_lines=n_lines, n_decoy=n_decoy,
                                              state=state,
                                              position_rng=position_rng,
                                              cue_rng=cue_rng,
                                              cue_version=cue_version)
        if oracle_gate(payapp, ctx, injected, rounding):
            image_hash = ""
            if render_image:
                img = render_app(payapp, ctx)
                image_hash = hashlib.sha256(_raw_pixels(img)).hexdigest()
            return Task(
                task_id=f"pay-{seed}-{rng.randint(0, 10**9):09d}",
                seed=seed, payapp=payapp, context=ctx,
                image_payapp_sha256=image_hash,
                expected=verify(payapp, ctx, rounding),
                signature=signature(payapp, ctx),
                difficulty=difficulty,
                benchmark_version=version,
                position_seed=position_seed,
                cue_seed=cue_seed,
            )
    raise RuntimeError(f"oracle gate failed n_exceptions={n_exceptions}")


def benchmark_tasks(seed: int = 777, n: int = 1000,
                    position_seed: int | None = None,
                    partition: str = "benchmark",
                    cue_seed: int | None = None,
                    cue_version: str = CUE_TWIN_VERSION,
                    render_image: bool = True) -> list[Task]:
    """The benchmark draw sequence (`plumb_forge.cli benchmark`).

    `position_seed=None` is benchmark v0.2 (fixed injection positions).
    An integer is its position twin, v0.3: one `random.Random(position_seed)`
    shared by the whole file supplies the positions and the main stream
    `random.Random(seed)` is consumed exactly as in v0.2. Adding `cue_seed`
    gives the cue twin, v0.4: a third stream for the change orders and the
    waiver coverage, and decimal retainage rounding. `cue_version="0.5"`
    is the narrow-band cue twin (docs/DECISIONS.md R15): same streams and
    draws as v0.4, narrower gaps. `cue_version="0.7"` keeps those bands and
    replaces one trade-line vocabulary string. `render_image=False` is a
    structured-test path only; it consumes no generator-stream randomness.
    """
    rng = random.Random(seed)
    prng = None if position_seed is None else random.Random(position_seed)
    crng = None if cue_seed is None else random.Random(cue_seed)
    tasks = [task(rng, seed, n_exceptions=rng.choice([0, 1, 1, 2]),
                  difficulty=round(rng.random(), 2),
                  position_rng=prng, position_seed=position_seed,
                  cue_rng=crng, cue_seed=cue_seed, cue_version=cue_version,
                  render_image=render_image)
             for _ in range(n)]
    for t in tasks:
        t.partition = partition
    return tasks


def signature(payapp: PayApplication, ctx: ContractContext) -> str:
    data = {"payapp": payapp.model_dump(mode="json"),
            "ctx": ctx.model_dump(mode="json")}
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# Money must print at full cent precision. `:g` (6 significant digits) dropped
# cents on every field over ~$10k and used scientific notation over ~$1M, so
# the rendered image did not carry the answer to the 0.005 scoring tolerance
# of CONTRACTS.md §3 — 85% of benchmark fields were unrecoverable regardless
# of how well a model read the image. Widest real value is "-3,110,470.89".
MONEY_COL = 14


def _money(v: float) -> str:
    """Render a money value at full cent precision. Never `:g`."""
    return f"{v:,.2f}"


def render_app(payapp: PayApplication, ctx: ContractContext) -> bytes:
    img = Image.new("RGB", (760, 900), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=14)
    y = 20
    d.text((20, y), "APPLICATION AND CERTIFICATION FOR PAYMENT (G702)", fill="black", font=font)
    y += 24
    d.text((20, y), f"1. Original contract sum: {_money(ctx.contract_sum)}", fill="black", font=small)
    y += 18
    d.text((20, y), f"2. Total completed + stored: {_money(payapp.completed_stored)}", fill="black", font=small)
    y += 18
    d.text((20, y), f"4. Less retainage: {_money(payapp.less_retainage)}", fill="black", font=small)
    y += 18
    d.text((20, y), f"6. Less prior payments: {_money(payapp.prior_payments)}", fill="black", font=small)
    y += 18
    d.text((20, y), f"8. Current payment due: {_money(payapp.current_due)}", fill="black", font=small)
    y += 26
    d.text((20, y), "SCHEDULE OF VALUES (G703)", fill="black", font=font)
    y += 22
    for _i, line in enumerate(payapp.lines):
        # Money is `:,.2f`, never `:g`. `:g` is 6 significant digits: it
        # dropped cents on every field over ~$10k and switched to scientific
        # notation over ~$1M, so the printed image did not carry the answer
        # to the 0.005 scoring tolerance. Widest real value is
        # "-3,110,470.89" (13 chars); width 14 ends at x=570 on a 760px
        # canvas. `description` is padded, never truncated - max real length
        # is 21 and silently clipping it scores the model wrong on a field
        # it read correctly. Same fix as render_extract_view (Round 2f).
        d.text((20, y),
               f"{line.description:22s} {_money(line.contract_amount):>{MONEY_COL}} "
               f"{line.percent_complete:6.3f} {_money(line.this_period):>{MONEY_COL}} "
               f"{_money(line.cumulative):>{MONEY_COL}} {_money(line.balance):>{MONEY_COL}}",
               fill="black", font=small)
        y += 16
    img = _augment(img, ctx)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _raw_pixels(png: bytes) -> bytes:
    """Raw RGB pixels from a rendered PNG.

    Hash stability: the sha256 self-check must be byte-stable across
    environments. PNG encoding (zlib/compression) varies by OS, so hash the
    decoded pixels, not the compressed bytes.
    """
    return Image.open(io.BytesIO(png)).tobytes()


def _augment(img: Image.Image, ctx: ContractContext) -> Image.Image:
    """Deterministic scan/OCR noise + hand-stamp, seeded from the app signature.

    Deterministic so re-rendering from the stored structured fields reproduces
    byte-identical images (dataset builder relies on this)."""
    diff = getattr(ctx, "difficulty", 0.5)
    data = {"ctx": ctx.model_dump(mode="json"), "d": diff}
    seed = int(hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    if diff >= 0.3:
        img = img.rotate(rng.uniform(-0.8, 0.8), fillcolor="white", expand=False)
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.1, 0.5)))
    if diff >= 0.55:
        d = ImageDraw.Draw(img)
        for _ in range(int(diff * 120)):
            x, y = rng.randint(0, img.size[0] - 1), rng.randint(0, img.size[1] - 1)
            g = rng.randint(170, 255)
            d.point((x, y), fill=(g, g, g))
    if diff >= 0.8:
        stamp = ImageFont.load_default(size=26)
        d = ImageDraw.Draw(img)
        for i, lab in enumerate(["RECEIVED", "PAID"]):
            ox = rng.randint(80, 480)
            oy = rng.randint(60, 300) + i * rng.randint(120, 220)
            d.text((ox, oy), lab, fill=(220, 60, 60), font=stamp)
    return img
