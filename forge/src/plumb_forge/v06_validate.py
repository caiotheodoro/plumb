"""v0.6 independent-oracle agreement, mutation and rendering validation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter

from .schema import ExceptionType, Task
from .v06_generate import make_valid_v06_base
from .v06_oracle import verify_v06
from .verify import retainage_due
from .v06_oracle_independent import verify_v06_independent
from .v06_render import layout_check, legibility_check, render_packet

MUTATIONS = [
    "line_arithmetic_plus_cent", "balance_plus_cent", "completed_stored_plus_cent",
    "retainage_plus_cent", "percent_inconsistency_low", "percent_inconsistency_high",
    "unbacked_prior_payment_increase", "unbacked_prior_payment_decrease",
    "nan_money", "missing_money", "waiver_mismatch", "wrong_change_order_entitlement",
    "duplicated_change_order", "noop",
]

MUTATION_TARGET = {
    "line_arithmetic_plus_cent": ExceptionType.MATH_ERROR,
    "balance_plus_cent": ExceptionType.MATH_ERROR,
    "completed_stored_plus_cent": ExceptionType.TOTAL_MISMATCH,
    "retainage_plus_cent": ExceptionType.RETAINAGE_ERROR,
    "percent_inconsistency_low": ExceptionType.PERCENT_INCONSISTENT,
    "percent_inconsistency_high": ExceptionType.PERCENT_INCONSISTENT,
    "unbacked_prior_payment_increase": ExceptionType.PRIOR_PAYMENT_ERROR,
    "unbacked_prior_payment_decrease": ExceptionType.PRIOR_PAYMENT_ERROR,
    "waiver_mismatch": ExceptionType.WAIVER_MISSING,
    "wrong_change_order_entitlement": ExceptionType.CO_EXCEEDED,
    "duplicated_change_order": ExceptionType.DOUBLE_COUNT,
}
SCHEMA_INVALID = {"nan_money", "missing_money"}


def _betacf(a: float, b: float, x: float) -> float:
    # Continued fraction for incomplete beta, Numerical Recipes form.
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    ln_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log1p(-x))
    bt = math.exp(ln_bt)
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_quantile(p: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if regularized_beta(mid, a, b) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(successes: int, n: int, alpha: float = 0.05) -> dict:
    """Exact two-sided Clopper-Pearson interval, numerically evaluated."""
    if n == 0:
        return {"lower": None, "upper": None, "successes": 0, "n": 0}
    lower = 0.0 if successes == 0 else beta_quantile(alpha / 2, successes, n - successes + 1)
    upper = 1.0 if successes == n else beta_quantile(1 - alpha / 2, successes + 1, n - successes)
    return {"lower": lower, "upper": upper, "successes": successes, "n": n,
            "confidence": 1 - alpha, "method": "exact Clopper-Pearson"}


def key_verdict(v):
    if v is None:
        return None
    return (v.verdict, sorted((e.type.value, e.severity.value, " ".join(e.line.casefold().split()))
                              for e in v.exceptions))


def agree(prod: Task) -> bool:
    a = verify_v06(prod.payapp, prod.context)
    bad, b = verify_v06_independent(prod.payapp, prod.context)
    if a.invalid_reasons or bad:
        return sorted(a.invalid_reasons) == sorted(bad)
    return key_verdict(a.verdict) == key_verdict(b)


def mutate_task(task: Task, mutation: str) -> Task:
    """Apply a deterministic in-scope mutation to a deep copy."""
    t = task.model_copy(deep=True)
    if mutation == "noop":
        return t
    if mutation == "line_arithmetic_plus_cent":
        t.payapp.lines[0].this_period = round(t.payapp.lines[0].this_period + 0.01, 2)
    elif mutation == "balance_plus_cent":
        t.payapp.lines[0].balance = round(t.payapp.lines[0].balance + 0.01, 2)
    elif mutation == "completed_stored_plus_cent":
        t.payapp.completed_stored = round(t.payapp.completed_stored + 0.01, 2)
    elif mutation == "retainage_plus_cent":
        t.payapp.less_retainage = round(t.payapp.less_retainage + 0.01, 2)
    elif mutation == "percent_inconsistency_low":
        t.payapp.lines[0].percent_complete = round(t.payapp.lines[0].percent_complete - 0.01, 3)
    elif mutation == "percent_inconsistency_high":
        t.payapp.lines[0].percent_complete = round(t.payapp.lines[0].percent_complete + 0.01, 3)
    elif mutation == "unbacked_prior_payment_increase":
        t.payapp.prior_payments = round(t.payapp.prior_payments + 0.01, 2)
        t.payapp.current_due = round(t.payapp.completed_stored - t.payapp.less_retainage - t.payapp.prior_payments, 2)
    elif mutation == "unbacked_prior_payment_decrease":
        t.payapp.prior_payments = round(t.payapp.prior_payments - 0.01, 2)
        t.payapp.current_due = round(t.payapp.completed_stored - t.payapp.less_retainage - t.payapp.prior_payments, 2)
    elif mutation == "nan_money":
        t.payapp.lines[0].contract_amount = float("nan")
    elif mutation == "missing_money":
        t.context.prior_payment_certified = None
    elif mutation == "waiver_mismatch":
        t.context.waiver_amount = round(max(0.0, t.payapp.current_due - 0.01), 2)
    elif mutation == "wrong_change_order_entitlement":
        co = t.context.change_orders[0]
        co.approved_amount = round(max(0.0, co.applied_amount - 0.01), 2)
    elif mutation == "duplicated_change_order":
        co = copy.deepcopy(t.context.change_orders[0])
        t.context.change_orders.append(co)
    else:
        raise ValueError(f"unknown mutation {mutation}")
    return t


def mutation_eligible(task: Task, mutation: str) -> bool:
    if mutation == "noop":
        return True
    if mutation in SCHEMA_INVALID:
        return True
    target = MUTATION_TARGET[mutation]
    gold_types = {e.type for e in task.expected.exceptions}
    if target in gold_types:
        return False
    if mutation.startswith("percent") and not task.payapp.lines:
        return False
    if mutation == "percent_inconsistency_low" and task.payapp.lines[0].percent_complete <= 0.011:
        return False
    if mutation == "unbacked_prior_payment_decrease" and task.payapp.prior_payments <= 0.01:
        return False
    if mutation in {"waiver_mismatch", "wrong_change_order_entitlement", "duplicated_change_order"} and not task.context.change_orders:
        return False
    if mutation == "waiver_mismatch" and task.payapp.current_due <= 0.01:
        return False
    return True


def mutation_outcome(task: Task, mutation: str) -> dict:
    mt = mutate_task(task, mutation)
    prod = verify_v06(mt.payapp, mt.context)
    bad, ind = verify_v06_independent(mt.payapp, mt.context)
    agreement = sorted(prod.invalid_reasons) == sorted(bad) if (prod.invalid_reasons or bad) else key_verdict(prod.verdict) == key_verdict(ind)
    if mutation in SCHEMA_INVALID:
        ok = bool(prod.invalid_reasons) and agreement
    elif mutation == "noop":
        ok = prod.valid and key_verdict(prod.verdict) == key_verdict(task.expected) and agreement
    else:
        target = MUTATION_TARGET[mutation]
        before = Counter(e.type for e in task.expected.exceptions)
        after = Counter(e.type for e in prod.verdict.exceptions) if prod.valid else Counter()
        ok = prod.valid and after[target] > before[target] and agreement
    return {"mutation": mutation, "base_task_id": task.task_id, "ok": ok,
            "oracle_agreement": agreement,
            "invalid_reasons": prod.invalid_reasons,
            "types": sorted(e.type.value for e in prod.verdict.exceptions) if prod.valid else []}


def task_agreement_status(t: Task) -> tuple[bool, bool]:
    """Return (schema_invalid, oracle_disagreement) for one task."""
    a = verify_v06(t.payapp, t.context)
    bad, b = verify_v06_independent(t.payapp, t.context)
    disagree = (sorted(a.invalid_reasons) != sorted(bad)) or (a.valid and key_verdict(a.verdict) != key_verdict(b))
    return bool(a.invalid_reasons), disagree


def validate_oracle_frame(tasks: list[Task], seeds: list[int] | None = None,
                          mutation_per_seed: int = 5,
                          legibility_sample: int = 0) -> dict:
    """Run agreement, mutation and rendering gates over a task frame.

    Full-frame agreement is exact over whatever frame is passed. Mutation
    eligibility uses the input order, which the pipeline freezes as task-id
    order within each seed.
    """
    # Four worker processes match the frozen shared-VM cap. map preserves the
    # frozen input order, so disagreement indexes are deterministic.
    import multiprocessing as mp
    with mp.Pool(min(4, max(1, len(tasks)))) as pool:
        statuses = pool.map(task_agreement_status, tasks, chunksize=10)
    disagreements = []
    invalid_schema = []
    for t, (bad_schema, disagree) in zip(tasks, statuses):
        if bad_schema:
            invalid_schema.append(t.task_id)
        if disagree:
            disagreements.append(t.task_id)

    by_seed: dict[int, list[Task]] = {}
    for t in tasks:
        by_seed.setdefault(t.seed, []).append(t)
    mutation_rows = []
    for seed, rows in sorted(by_seed.items()):
        for mutation in MUTATIONS:
            eligible = [t for t in rows if mutation_eligible(t, mutation)]
            chosen = eligible[:mutation_per_seed]
            if len(chosen) < mutation_per_seed:
                mutation_rows.append({"mutation": mutation, "seed": seed, "ok": False,
                                      "error": f"only {len(chosen)} eligible"})
            for t in chosen:
                row = mutation_outcome(t, mutation)
                row["seed"] = seed
                mutation_rows.append(row)

    mutation_summary = {}
    for mutation in MUTATIONS:
        rows = [r for r in mutation_rows if r["mutation"] == mutation]
        mutation_summary[mutation] = {"ok": sum(1 for r in rows if r.get("ok")),
                                      "total": len(rows),
                                      "pass": bool(rows) and all(r.get("ok") for r in rows)}
    layout_failures = [t.task_id for t in tasks if not layout_check(t)["ok"]]
    legibility_rows = []
    if legibility_sample:
        for t in tasks[:legibility_sample]:
            r = render_packet(t)
            leg = legibility_check(t, r)
            legibility_rows.append({"task_id": t.task_id, "ok": leg["ok"],
                                    "min_agreement": min(p["agreement"] for p in leg["pages"])})
    mutation_pass = all(x["pass"] for x in mutation_summary.values())
    adversarial_pass = all(x["pass"] for x in adversarial_cases())
    gate = (not disagreements and not invalid_schema and mutation_pass and not layout_failures
            and adversarial_pass and all(r["ok"] for r in legibility_rows))
    return {
        "schema": "plumb.oracle_validation_v06/1",
        "independent_implementation": "plumb_forge.v06_oracle_independent",
        "independent_source_sha256": source_hash("plumb_forge/v06_oracle_independent.py"),
        "frame_size": len(tasks),
        "agreement_count": len(tasks) - len(disagreements),
        "agreement_interval": clopper_pearson(len(tasks) - len(disagreements), len(tasks)),
        "disagreement_count": len(disagreements),
        "disagreements": disagreements[:100],
        "schema_invalid_count": len(invalid_schema),
        "mutation_summary": mutation_summary,
        "mutation_rows": mutation_rows,
        "layout_failure_count": len(layout_failures),
        "layout_failures": layout_failures[:100],
        "legibility_rows": legibility_rows,
        "correlated_misreading_limitation": "Both implementations read the same frozen contract; agreement and mutations reduce but cannot eliminate correlated contract-misreading risk. Hand-written adversarial cases are required in the validation artifact.",
        "adversarial_cases_pass": adversarial_pass,
        "gate_pass": gate,
    }


def source_hash(relative: str) -> str:
    import pathlib
    root = pathlib.Path(__file__).resolve().parent
    name = relative.split("/", 1)[1] if "/" in relative else relative
    path = root / name
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "unavailable"


def adversarial_cases() -> list[dict]:
    """Executable hand-written contract traps, not prose annotations."""
    import random
    rows = []

    payapp, ctx = make_valid_v06_base(random.Random(8801), 0.5)
    line = payapp.lines[0]
    original_contract = line.contract_amount
    line.contract_amount = 2000.0
    ctx.contract_sum = round(ctx.contract_sum + line.contract_amount - original_contract, 2)
    line.cumulative = 1001.0
    ctx.prior_cumulative[line.description] = 0.0
    line.this_period = line.cumulative
    line.balance = 999.0
    # Exact ratio 1001/2000 = 0.5005. Printed 0.500 is exactly one half-step
    # below it; boundary equality is not an exception.
    line.percent_complete = 0.500
    payapp.completed_stored = round(sum(x.cumulative for x in payapp.lines), 2)
    payapp.less_retainage = retainage_due(payapp.completed_stored, ctx.retainage_pct, "decimal")
    payapp.current_due = round(payapp.completed_stored - payapp.less_retainage - payapp.prior_payments, 2)
    res = verify_v06(payapp, ctx)
    seen = [e.type.value for e in res.verdict.exceptions]
    rows.append({"name": "percent_boundary_equality_not_exception", "rule": "PERCENT_INCONSISTENT",
                 "expect": "no exception at exactly -0.0005", "observed_types": seen,
                 "pass": "PERCENT_INCONSISTENT" not in seen and res.valid})

    payapp2, ctx2 = make_valid_v06_base(random.Random(8802), 0.5)
    # Certified cash prior may exceed earned less retainage, producing negative
    # current due. Negative due is finite arithmetic, not a schema violation.
    ctx2.prior_payment_certified = round(payapp2.completed_stored - payapp2.less_retainage + 1.0, 2)
    payapp2.prior_payments = ctx2.prior_payment_certified
    payapp2.current_due = round(payapp2.completed_stored - payapp2.less_retainage - payapp2.prior_payments, 2)
    res2 = verify_v06(payapp2, ctx2)
    rows.append({"name": "negative_current_due_schema_valid", "rule": "input validation",
                 "expect": "not schema-invalid solely for sign", "current_due": payapp2.current_due,
                 "invalid_reasons": res2.invalid_reasons,
                 "pass": payapp2.current_due < 0 and res2.valid})

    payapp3, ctx3 = make_valid_v06_base(random.Random(8803), 0.5)
    res3 = verify_v06(payapp3, ctx3)
    seen3 = [e.type.value for e in res3.verdict.exceptions]
    rows.append({"name": "cash_prior_not_line_prior_identity", "rule": "PRIOR_PAYMENT_ERROR",
                 "expect": "certified total is the support comparison, not sum of line priors",
                 "observed_types": seen3,
                 "pass": "PRIOR_PAYMENT_ERROR" not in seen3 and res3.valid})
    return rows
