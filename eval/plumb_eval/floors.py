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

Cue floors (precision 1.0 rule sets; the comparator for any model row is the
best of these on the SAME file, not always-FLAG):
  cues_position_fixed            five cues, no arithmetic, three of them tied
                                 to the first / last schedule line
  cues_position_fixed_plus_sub   the same plus ONE subtraction on line 1
                                 (this row does arithmetic; it is labelled)
  cues_position_blind            five cues, no arithmetic, no line position.
                                 Identical on v0.2 and v0.3 by construction:
                                 randomising positions does not remove it.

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
from collections.abc import Callable

from plumb_forge import BENCHMARK_VERSION
from plumb_forge.schema import (
    HISTORICAL_EXCEPTION_TYPES,
    Exception_,
    ExceptionType,
    Task,
    Verdict,
)
from plumb_forge.score import score_predictions, summarize, verdict_correct
from plumb_forge.verify import _SEV, retainage_due, verify, verify_task
from plumb_forge.version import task_rounding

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
    return _verdict([_bare(t) for t in HISTORICAL_EXCEPTION_TYPES])


def flag_high(task: Task) -> Verdict:
    return _verdict([_bare(t) for t in HIGH_TYPES])


def make_random_one(seed: int = 0) -> Callable[[Task], Verdict]:
    rng = random.Random(seed)
    types = list(HISTORICAL_EXCEPTION_TYPES)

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


# --- cue floors -----------------------------------------------------------
# Each cue is one comparison on fields the T-text prompt prints. None sums a
# column; only `_cue_math_line1` subtracts.

def _cue_co(task: Task) -> list[Exception_]:
    hit = any(co.applied_amount != 0 for co in task.context.change_orders)
    return [_bare(T.CO_EXCEEDED)] if hit else []


def _cue_waiver(task: Task) -> list[Exception_]:
    hit = task.context.waiver_amount != task.payapp.current_due
    return [_bare(T.WAIVER_MISSING)] if hit else []


def _cue_dup_first_last(task: Task) -> list[Exception_]:
    d = [ln.description for ln in task.payapp.lines]
    return [_bare(T.DOUBLE_COUNT)] if len(d) > 1 and d[0] == d[-1] else []


def _cue_dup_any(task: Task) -> list[Exception_]:
    d = [ln.description for ln in task.payapp.lines]
    return [_bare(T.DOUBLE_COUNT)] if len(set(d)) != len(d) else []


def _cue_pct_line1(task: Task) -> list[Exception_]:
    hit = task.payapp.lines[0].percent_complete > 1
    return [_bare(T.PERCENT_OVERSTATED)] if hit else []


def _cue_pct_any(task: Task) -> list[Exception_]:
    hit = any(ln.percent_complete > 1 for ln in task.payapp.lines)
    return [_bare(T.PERCENT_OVERSTATED)] if hit else []


def _cue_over_last(task: Task) -> list[Exception_]:
    ln = task.payapp.lines[-1]
    return [_bare(T.OVERPAYMENT)] if ln.cumulative > ln.contract_amount + 0.005 else []


def _cue_negative_balance_any(task: Task) -> list[Exception_]:
    hit = any(ln.balance < 0 for ln in task.payapp.lines)
    return [_bare(T.OVERPAYMENT)] if hit else []


def _cue_math_line1(task: Task) -> list[Exception_]:
    """The one subtraction: this-period vs cumulative - prior, line 1 only."""
    ln = task.payapp.lines[0]
    prior = task.context.prior_cumulative.get(ln.description, 0.0)
    hit = abs(ln.this_period - round(ln.cumulative - prior, 2)) > 0.005
    return [_bare(T.MATH_ERROR)] if hit else []


def _cue_set(*cues) -> Callable[[Task], Verdict]:
    def predict(task: Task) -> Verdict:
        return _verdict([e for cue in cues for e in cue(task)])
    return predict


cues_position_fixed = _cue_set(_cue_co, _cue_waiver, _cue_dup_first_last,
                               _cue_pct_line1, _cue_over_last)
cues_position_fixed_plus_sub = _cue_set(_cue_co, _cue_waiver, _cue_dup_first_last,
                                        _cue_pct_line1, _cue_over_last,
                                        _cue_math_line1)
cues_position_blind = _cue_set(_cue_co, _cue_waiver, _cue_dup_any,
                               _cue_pct_any, _cue_negative_balance_any)

CUE_FLOORS = ("cues_position_fixed", "cues_position_fixed_plus_sub",
              "cues_position_blind")


def oracle(task: Task) -> Verdict:
    return task.expected


def oracle_rounded(task: Task) -> Verdict:
    p = task.payapp.model_copy(deep=True)
    c = task.context.model_copy(deep=True)
    for ln in p.lines:
        ln.contract_amount = float(round(ln.contract_amount))
        ln.this_period = float(round(ln.this_period))
        ln.cumulative = float(round(ln.cumulative))
        ln.balance = float(round(ln.balance))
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
    return verify(p, c, task_rounding(task))


def oracle_first_last(task: Task) -> Verdict:
    n = len(task.payapp.lines)
    keep = []
    for e in verify_task(task).exceptions:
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
                fig = [sum(ln.cumulative for ln in p.lines)]
        elif e.type == T.RETAINAGE_ERROR:
            fig = [retainage_due(p.completed_stored, c.retainage_pct,
                                 task_rounding(task))]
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
        "cues_position_fixed": cues_position_fixed,
        "cues_position_fixed_plus_sub": cues_position_fixed_plus_sub,
        "cues_position_blind": cues_position_blind,
        "oracle": oracle,
        "cent_exact": cent_exact,
        "oracle_rounded": oracle_rounded,
        "oracle_first_last": oracle_first_last,
    }


METRICS = ("severity_weighted_recall", "high_recall", "precision",
           "corrected_figure_exact_match", "false_positives_per_task",
           "verdict_accuracy", "flag_rate", "parse_rate", "n_emitted")


def run_floors(tasks: list[Task], seed: int = 0,
               legacy_vacuous_precision: bool = False
               ) -> dict[str, dict[str, float | None]]:
    out = {}
    for name, predict in predictors(seed).items():
        rows = [score_predictions(t.expected, predict(t)) for t in tasks]
        s = summarize(rows, legacy_vacuous_precision=legacy_vacuous_precision)
        out[name] = {k: (None if s[k] is None else round(s[k], 6))
                     for k in METRICS}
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


def generate_benchmark(seed: int = 777, n: int = 1000,
                       position_seed: int | None = None) -> list[Task]:
    """Same draw sequence as `plumb_forge.cli benchmark` (it is the same
    function). `position_seed` selects the v0.3 position twin."""
    from plumb_forge.generate import benchmark_tasks
    return benchmark_tasks(seed, n, position_seed)


def image_digest(tasks: list[Task]) -> str:
    return hashlib.sha256("".join(
        t.image_payapp_sha256 for t in tasks).encode()).hexdigest()


def best_cheap_floor(floors: dict[str, dict[str, float | None]]) -> dict:
    """The comparator for a model row on this file: the model-free row with
    the highest verdict accuracy among the floors that read no gold."""
    names = ("always_pass", "flag_all", "flag_high", "random_one",
             "context_only") + CUE_FLOORS
    best = max(names, key=lambda k: (floors[k]["verdict_accuracy"],
                                     floors[k]["severity_weighted_recall"]))
    return {"predictor": best,
            "verdict_accuracy": floors[best]["verdict_accuracy"],
            "severity_weighted_recall": floors[best]["severity_weighted_recall"],
            "precision": floors[best]["precision"]}


def first_last_share(tasks: list[Task]) -> dict:
    """Share of line-level gold exceptions cited on the first or last line."""
    hit = total = 0
    for d in position_audit(tasks).values():
        hit += d["first"] + d["last"]
        total += d["first"] + d["last"] + d["other"]
    return {"first_or_last": hit, "line_level_gold": total,
            "share": round(hit / total, 6) if total else None}


def pairing_audit(a: list[Task], b: list[Task]) -> dict:
    """Is `b` a pure position twin of `a`? Same ids in the same order, same
    gold exception-type multiset per task, stored gold equal to the oracle."""
    def types(t):
        return sorted(e.type.value for e in t.expected.exceptions)
    return {
        "n": len(a),
        "same_task_ids_in_order": [t.task_id for t in a] == [t.task_id for t in b],
        "tasks_with_equal_gold_type_multiset":
            sum(1 for x, y in zip(a, b, strict=False) if types(x) == types(y)),
        "tasks_with_equal_difficulty_state_and_summary_shape":
            sum(1 for x, y in zip(a, b, strict=False)
                if (x.difficulty, x.context.state, len(x.payapp.lines))
                == (y.difficulty, y.context.state, len(y.payapp.lines))),
        "tasks_whose_content_signature_differs":
            sum(1 for x, y in zip(a, b, strict=False) if x.signature != y.signature),
        "stored_gold_equals_fresh_oracle":
            sum(1 for t in b if t.expected == verify_task(t)),
    }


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


POSITION_SEED = 303  # docs/DECISIONS.md, 2026-12-02: v0.3 position seed


def _version_block(tasks: list[Task], prefix: int, floor_seed: int,
                   legacy_vacuous_precision: bool = False) -> dict:
    head = tasks[:prefix]
    floors = run_floors(tasks, floor_seed, legacy_vacuous_precision)
    return {
        "floors": floors,
        "best_cheap_floor": best_cheap_floor(floors),
        "gold_figure_audit": gold_figure_audit(tasks),
        "injection_position_audit": position_audit(tasks),
        "line_level_gold_on_first_or_last_line": first_last_share(tasks),
        # Cheap drift gate: eval/tests/test_floors.py regenerates this prefix
        # and requires equality, so a generator/verifier/scorer change cannot
        # leave this file stale without a failing test.
        "prefix": {
            "n": prefix,
            "signature_digest_sha256": signature_digest(head),
            "floors": run_floors(head, floor_seed, legacy_vacuous_precision),
            "gold_figure_audit": gold_figure_audit(head),
        },
    }


def build_report(seed: int = 777, n: int = 1000, prefix: int = 200,
                 floor_seed: int = 0, position_seed: int = POSITION_SEED,
                 legacy_vacuous_precision: bool = False) -> dict:
    from plumb_forge.version import POSITION_TWIN_VERSION, tasks_version
    tasks = generate_benchmark(seed, n)
    twin = generate_benchmark(seed, n, position_seed)
    assert tasks_version(tasks) == BENCHMARK_VERSION
    assert tasks_version(twin) == POSITION_TWIN_VERSION
    return {
        "what": "Model-free floors and instrument controls for the Plumb "
                "benchmark. Regenerate with `make floors`.",
        "benchmark_version": BENCHMARK_VERSION,
        "benchmark": {
            "seed": seed, "n": n,
            "n_flag": sum(1 for t in tasks if t.expected.verdict == "FLAG"),
            "signature_digest_sha256": signature_digest(tasks),
            "image_digest_sha256": image_digest(tasks),
        },
        "random_one_seed": floor_seed,
        "verdict_accuracy_definition":
            "predicted FLAG iff >=1 exception emitted; unparseable = wrong",
        **_version_block(tasks, prefix, floor_seed, legacy_vacuous_precision),
        # The position twin. Same seed, ids and gold types; line-level
        # injections at positions drawn from `position_seed`.
        "v" + POSITION_TWIN_VERSION: {
            "benchmark_version": POSITION_TWIN_VERSION,
            "benchmark": {
                "seed": seed, "n": n, "position_seed": position_seed,
                "n_flag": sum(1 for t in twin if t.expected.verdict == "FLAG"),
                "signature_digest_sha256": signature_digest(twin),
                "image_digest_sha256": image_digest(twin),
            },
            "pairing_with_v" + BENCHMARK_VERSION: pairing_audit(tasks, twin),
            **_version_block(twin, prefix, floor_seed, legacy_vacuous_precision),
        },
    }
