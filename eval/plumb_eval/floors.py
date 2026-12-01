"""Trivial floors, ceilings and negative controls for the seed-777 benchmark.

Every published row should be read against these. None calls a model: each
predictor is a few lines of deterministic code, so the numbers regenerate
anywhere (`make floors` -> docs/FLOORS.json).

Floors (no reading of the pay-app arithmetic):
  always_pass        emit nothing
  flag_all           emit all nine exception types on every task
  flag_high          emit the four HIGH types on every task
  random_one         emit one uniformly random type (seeded)
  context_only       two comparisons on contract-context fields; never reads
                     a schedule line

Controls on the instrument itself:
  oracle             stored gold; must be 1.0 everywhere (harness self-check)
  cent_exact         correct types, with every corrected figure RECOMPUTED
                     here from the task fields and printed to the cent. It
                     never copies a gold string, so it measures whether the
                     gold strings accept a correct independent answer.
  oracle_rounded     oracle run on fields rounded to whole dollars (what a
                     perfect verifier does with a cent-lossy reader)
  oracle_first_last  oracle that may only cite the first or last schedule
                     line; near 1.0 means injection position is predictable
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Callable

from plumb_forge import BENCHMARK_VERSION
from plumb_forge.schema import (
    ExceptionType,
    Exception_,
    Task,
    Verdict,
)
from plumb_forge.score import score_predictions, summarize, verdict_correct
from plumb_forge.verify import _SEV, verify

T = ExceptionType
HIGH_TYPES = [T.MATH_ERROR, T.OVERPAYMENT, T.CO_EXCEEDED, T.TOTAL_MISMATCH]
_LINE_CITE = re.compile(r"^G703 line (\d+)$")


def _bare(t: ExceptionType) -> Exception_:
    return Exception_(type=t, severity=_SEV[t], line="", observed="",
                      corrected="", citation="", correction="")


def _verdict(excs: list[Exception_]) -> Verdict:
    return Verdict(verdict="FLAG" if excs else "PASS", exceptions=excs)


def always_pass(task: Task) -> Verdict:
    return _verdict([])


def flag_all(task: Task) -> Verdict:
    return _verdict([_bare(t) for t in T])


def flag_high(task: Task) -> Verdict:
    return _verdict([_bare(t) for t in HIGH_TYPES])


def make_random_one(seed: int = 0) -> Callable[[Task], Verdict]:
    rng = random.Random(seed)
    types = list(T)

    def predict(task: Task) -> Verdict:
        return _verdict([_bare(rng.choice(types))])
    return predict


def context_only(task: Task) -> Verdict:
    """Reads change orders, the waiver amount and current_due. Nothing else."""
    out = []
    if any(co.applied_amount > co.approved_amount + 0.005
           for co in task.context.change_orders):
        out.append(_bare(T.CO_EXCEEDED))
    if task.payapp.current_due > task.context.waiver_amount + 0.005:
        out.append(_bare(T.WAIVER_MISSING))
    return _verdict(out)


def oracle(task: Task) -> Verdict:
    return task.expected


def oracle_rounded(task: Task) -> Verdict:
    p = task.payapp.model_copy(deep=True)
    c = task.context.model_copy(deep=True)
    for l in p.lines:
        l.contract_amount = float(round(l.contract_amount))
        l.this_period = float(round(l.this_period))
        l.cumulative = float(round(l.cumulative))
        l.balance = float(round(l.balance))
    p.completed_stored = float(round(p.completed_stored))
    p.less_retainage = float(round(p.less_retainage))
    p.prior_payments = float(round(p.prior_payments))
    p.current_due = float(round(p.current_due))
    c.contract_sum = float(round(c.contract_sum))
    c.waiver_amount = float(round(c.waiver_amount))
    c.prior_cumulative = {k: float(round(v))
                          for k, v in c.prior_cumulative.items()}
    for co in c.change_orders:
        co.approved_amount = float(round(co.approved_amount))
        co.applied_amount = float(round(co.applied_amount))
    return verify(p, c)


def oracle_first_last(task: Task) -> Verdict:
    n = len(task.payapp.lines)
    keep = []
    for e in verify(task.payapp, task.context).exceptions:
        m = _LINE_CITE.match(e.citation)
        if m and int(m.group(1)) not in (1, n):
            continue
        keep.append(e)
    return _verdict(keep)


def true_corrected_figures(task: Task) -> list[tuple[Exception_, list[float] | None]]:
    """For each gold exception, the corrected money figure(s) recomputed from
    the task's structured fields, independently of the gold strings.

    `None` marks a non-monetary correction ("<= 1.0", "listed once").
    The recompute mirrors CONTRACTS.md §3, not verify.py's formatting.
    """
    p, c = task.payapp, task.context
    out: list[tuple[Exception_, list[float] | None]] = []
    cos = {f"CO {co.number}": co for co in c.change_orders}
    for e in task.expected.exceptions:
        fig: list[float] | None
        if e.type == T.MATH_ERROR:
            line = p.lines[int(_LINE_CITE.match(e.citation).group(1)) - 1]
            if e.corrected.startswith("balance"):
                fig = [round(line.contract_amount - line.cumulative, 2)]
            else:
                prior = c.prior_cumulative.get(line.description, 0.0)
                fig = [round(line.cumulative - prior, 2)]
        elif e.type == T.OVERPAYMENT:
            line = p.lines[int(_LINE_CITE.match(e.citation).group(1)) - 1]
            fig = [line.contract_amount]
        elif e.type == T.TOTAL_MISMATCH:
            if e.line == "G702 (1)":
                fig = [c.contract_sum]
            else:
                fig = [sum(l.cumulative for l in p.lines)]
        elif e.type == T.RETAINAGE_ERROR:
            fig = [round(p.completed_stored * c.retainage_pct, 2)]
        elif e.type == T.PRIOR_PAYMENT_ERROR:
            fig = [round(p.completed_stored - p.less_retainage
                         - p.prior_payments, 2)]
        elif e.type == T.CO_EXCEEDED:
            fig = [cos[e.line].approved_amount]
        elif e.type == T.WAIVER_MISSING:
            fig = [p.current_due]
        else:
            fig = None
        out.append((e, fig))
    return out


def cent_exact(task: Task) -> Verdict:
    excs = []
    for e, fig in true_corrected_figures(task):
        corrected = e.corrected if fig is None else \
            " ".join(f"{x:.2f}" for x in fig)
        excs.append(Exception_(type=e.type, severity=e.severity, line=e.line,
                               observed="", corrected=corrected,
                               citation=e.citation, correction=""))
    return _verdict(excs)


def predictors(seed: int = 0) -> dict[str, Callable[[Task], Verdict]]:
    return {
        "always_pass": always_pass,
        "flag_all": flag_all,
        "flag_high": flag_high,
        "random_one": make_random_one(seed),
        "context_only": context_only,
        "oracle": oracle,
        "cent_exact": cent_exact,
        "oracle_rounded": oracle_rounded,
        "oracle_first_last": oracle_first_last,
    }


METRICS = ("severity_weighted_recall", "high_recall", "precision",
           "corrected_figure_exact_match", "false_positives_per_task",
           "verdict_accuracy", "flag_rate", "parse_rate", "n_emitted")


def run_floors(tasks: list[Task], seed: int = 0) -> dict[str, dict[str, float]]:
    out = {}
    for name, predict in predictors(seed).items():
        rows = [score_predictions(t.expected, predict(t)) for t in tasks]
        s = summarize(rows)
        out[name] = {k: round(s[k], 6) for k in METRICS}
        assert abs(s["verdict_accuracy"]
                   - sum(verdict_correct(r) for r in rows) / len(rows)) < 1e-12
    return out


def gold_figure_audit(tasks: list[Task]) -> dict:
    """How many monetary gold `corrected` strings accept the true figure at
    the scorer's 0.005 tolerance. 0 rejections is the only acceptable value."""
    from plumb_forge.score import _corrected_match
    total = rejected = 0
    by_type: dict[str, list[int]] = {}
    for t in tasks:
        for e, fig in true_corrected_figures(t):
            if fig is None:
                continue
            ok = _corrected_match(e.corrected, " ".join(f"{x:.2f}" for x in fig))
            total += 1
            rejected += 0 if ok else 1
            b = by_type.setdefault(e.type.value, [0, 0])
            b[0] += 0 if ok else 1
            b[1] += 1
    return {"monetary_gold_figures": total, "rejecting_true_value": rejected,
            "by_type_rejected_of_total": dict(sorted(by_type.items()))}


def signature_digest(tasks: list[Task]) -> str:
    return hashlib.sha256("".join(t.signature for t in tasks).encode()).hexdigest()


def generate_benchmark(seed: int = 777, n: int = 1000) -> list[Task]:
    """Same draw sequence as `plumb_forge.cli benchmark`."""
    from plumb_forge.generate import task
    rng = random.Random(seed)
    tasks = [task(rng, seed, n_exceptions=rng.choice([0, 1, 1, 2]),
                  difficulty=round(rng.random(), 2)) for _ in range(n)]
    for t in tasks:
        t.partition = "benchmark"
    return tasks


def position_audit(tasks: list[Task]) -> dict:
    """Where line-level gold exceptions sit (first / last / other line)."""
    out: dict[str, dict[str, int]] = {}
    for t in tasks:
        n = len(t.payapp.lines)
        for e in t.expected.exceptions:
            m = _LINE_CITE.match(e.citation)
            if not m:
                continue
            k = int(m.group(1))
            pos = "first" if k == 1 else "last" if k == n else "other"
            d = out.setdefault(e.type.value, {"first": 0, "last": 0, "other": 0})
            d[pos] += 1
    return dict(sorted(out.items()))


def build_report(seed: int = 777, n: int = 1000, prefix: int = 200,
                 floor_seed: int = 0) -> dict:
    tasks = generate_benchmark(seed, n)
    head = tasks[:prefix]
    return {
        "what": "Model-free floors and instrument controls for the Plumb "
                "benchmark. Regenerate with `make floors`.",
        "benchmark_version": BENCHMARK_VERSION,
        "benchmark": {
            "seed": seed, "n": n,
            "n_flag": sum(1 for t in tasks if t.expected.verdict == "FLAG"),
            "signature_digest_sha256": signature_digest(tasks),
            "image_digest_sha256": hashlib.sha256("".join(
                t.image_payapp_sha256 for t in tasks).encode()).hexdigest(),
        },
        "random_one_seed": floor_seed,
        "verdict_accuracy_definition":
            "predicted FLAG iff >=1 exception emitted; unparseable = wrong",
        "floors": run_floors(tasks, floor_seed),
        "gold_figure_audit": gold_figure_audit(tasks),
        "injection_position_audit": position_audit(tasks),
        # Cheap drift gate: eval/tests/test_floors.py regenerates this prefix
        # and requires equality, so a generator/verifier/scorer change cannot
        # leave this file stale without a failing test.
        "prefix": {
            "n": prefix,
            "signature_digest_sha256": signature_digest(head),
            "floors": run_floors(head, floor_seed),
            "gold_figure_audit": gold_figure_audit(head),
        },
    }
