"""Benchmark v0.4, the cue twin of v0.3 (docs/DECISIONS.md R13).

v0.4 changes two things and nothing else: every form carries applied change
orders and a waiver coverage that is not the amount due, and the gold
retainage is rounded half-up in decimal. This module measures whether the
change did what it was made for:

- the presence cues that identify CO_EXCEEDED and WAIVER_MISSING on v0.3
  without comparing two amounts no longer separate on v0.4;
- no single printed context field, thresholded, separates either;
- v0.4 is a twin of v0.3 (same ids, same gold types per task);
- the Decimal rule program and the oracle agree on every v0.4 task.

It also reports what v0.4 does not change: the rule itself (one comparison
of two printed amounts) still decides both classes, and a program that
parses the prompt and does the arithmetic names the gold types on every
v0.4 task.
"""

from __future__ import annotations

from collections.abc import Callable

from plumb_forge.schema import ExceptionType as T
from plumb_forge.schema import Task
from plumb_forge.stats import shuffled_label_null_draws
from plumb_forge.verify import retainage_due, verify
from plumb_forge.version import CUE_TWIN_VERSION, tasks_version

from . import floors as F

CUE_SEED = 404  # docs/DECISIONS.md R13
# Acceptance bound on |TPR - FPR| of a presence cue on v0.4. Chosen after a
# first look at the v0.4 file (R13 says so); the generator leaves 10% of
# clean forms exactly on the boundary, so 0.10 is the designed value for the
# waiver cue and 0 for the change-order cue.
PRESENCE_J_BOUND = 0.15


def generate(seed: int = 777, n: int = 1000,
             position_seed: int = F.POSITION_SEED,
             cue_seed: int = CUE_SEED,
             cue_version: str = CUE_TWIN_VERSION) -> list[Task]:
    from plumb_forge.generate import benchmark_tasks
    tasks = benchmark_tasks(seed, n, position_seed, cue_seed=cue_seed,
                            cue_version=cue_version)
    assert tasks_version(tasks) == cue_version
    return tasks


def _types(t: Task) -> list[str]:
    return sorted(e.type.value for e in t.expected.exceptions)


# A presence cue reads whether something is there or whether two printed
# figures are the same string. None compares magnitudes.
PRESENCE_CUES: dict[str, tuple[T, Callable[[Task], bool]]] = {
    "co_applied_is_not_zero": (
        T.CO_EXCEEDED,
        lambda t: any(co.applied_amount != 0 for co in t.context.change_orders)),
    "co_applied_differs_from_approved": (
        T.CO_EXCEEDED,
        lambda t: any(co.applied_amount != co.approved_amount
                      for co in t.context.change_orders)),
    "more_than_one_change_order": (
        T.CO_EXCEEDED, lambda t: len(t.context.change_orders) > 1),
    "waiver_differs_from_amount_due": (
        T.WAIVER_MISSING,
        lambda t: t.context.waiver_amount != t.payapp.current_due),
}
# The two cues the v0.3 cue floors use (floors._cue_co, floors._cue_waiver).
FLOOR_CUES = ("co_applied_is_not_zero", "waiver_differs_from_amount_due")


def _rates(tasks: list[Task], cls: T, fires: Callable[[Task], bool]) -> dict:
    pos = [t for t in tasks if cls.value in _types(t)]
    neg = [t for t in tasks if cls.value not in _types(t)]
    tp, fp = sum(map(fires, pos)), sum(map(fires, neg))
    tpr, fpr = tp / len(pos), fp / len(neg)
    return {"class": cls.value, "positives": len(pos), "negatives": len(neg),
            "fires_on_positives": tp, "fires_on_negatives": fp,
            "tpr": round(tpr, 4), "fpr": round(fpr, 4),
            "tpr_minus_fpr": round(tpr - fpr, 4)}


def presence_cues(tasks: list[Task]) -> dict:
    return {name: _rates(tasks, cls, f)
            for name, (cls, f) in PRESENCE_CUES.items()}


# Single printed context fields. A threshold on one of them is a cue that
# reads one number and compares it with a constant, not with another figure
# on the form.
_FIELDS: dict[str, Callable[[Task], float]] = {
    "max_applied_amount": lambda t: max(
        co.applied_amount for co in t.context.change_orders),
    "max_approved_amount": lambda t: max(
        co.approved_amount for co in t.context.change_orders),
    "number_of_change_orders": lambda t: float(len(t.context.change_orders)),
    "waiver_amount": lambda t: t.context.waiver_amount,
    "current_due": lambda t: t.payapp.current_due,
    "applied_cents_digit_pair": lambda t: round(
        max(co.applied_amount for co in t.context.change_orders) * 100) % 100,
    "waiver_cents_digit_pair": lambda t: round(
        t.context.waiver_amount * 100) % 100,
}


def _best_stump(values: dict[str, list[float]], y: list[bool]) -> dict:
    n_pos, n_neg = sum(y), len(y) - sum(y)
    best = {"field": None, "threshold": None, "abs_tpr_minus_fpr": 0.0}
    for name, xs in values.items():
        order = sorted(zip(xs, y, strict=False))
        tp = fp = 0  # counts with value <= current cut
        for i, (x, lab) in enumerate(order):
            tp += lab
            fp += not lab
            if i + 1 < len(order) and order[i + 1][0] == x:
                continue
            j = abs(tp / n_pos - fp / n_neg)
            if j > best["abs_tpr_minus_fpr"]:
                best = {"field": name, "threshold": round(x, 2),
                        "abs_tpr_minus_fpr": round(j, 4)}
    return best


PERMUTATIONS = 200
PERMUTATION_SEED = 11


def best_single_field_threshold(tasks: list[Task], cls: T) -> dict:
    """The best |TPR - FPR| any rule `field > c` or `field <= c` reaches on
    this file, over every field in `_FIELDS` and every cut point. Fitted and
    scored on the same tasks, so it is biased upward: it is an upper bound
    on what such a cue gets, not an estimate."""
    y = [cls.value in _types(t) for t in tasks]
    values = {name: [f(t) for t in tasks] for name, f in _FIELDS.items()}
    best = _best_stump(values, y)
    # What the same search finds when the labels carry no information: the
    # class labels shuffled over the tasks.
    null = shuffled_label_null_draws(
        y,
        lambda shuffled: _best_stump(values, shuffled)["abs_tpr_minus_fpr"],
        permutations=PERMUTATIONS,
        seed=PERMUTATION_SEED,
    )
    null.sort()
    best["shuffled_labels"] = {
        "permutations": PERMUTATIONS, "seed": PERMUTATION_SEED,
        "median": null[len(null) // 2],
        "p95": null[int(0.95 * len(null)) - 1], "max": null[-1],
        "share_at_or_above_observed": round(
            sum(1 for v in null if v >= best["abs_tpr_minus_fpr"]) / len(null), 4)}
    return best


def rule_comparison(tasks: list[Task]) -> dict:
    """What v0.4 does not change: the rule itself, one comparison of two
    printed amounts per class (`floors.context_only`)."""
    out = {}
    for cls in (T.CO_EXCEEDED, T.WAIVER_MISSING):
        r = _rates(tasks, cls,
                   lambda t, c=cls: c in {e.type for e in F.context_only(t).exceptions})
        out[cls.value] = {k: r[k] for k in ("tpr", "fpr", "tpr_minus_fpr")}
    return out


def rounding_audit(tasks: list[Task]) -> dict:
    """Tasks whose gold exception types depend on the retainage rounding
    rule, and tasks where the Decimal rule program and the stored gold
    disagree on the multiset of exception types."""
    from .lmrow import rule_predict

    def ty(v):
        return sorted(e.type.value for e in v.exceptions)
    flt = dec = 0
    diff = []
    for t in tasks:
        g = _types(t)
        flt += ty(verify(t.payapp, t.context, "float")) != g
        dec += ty(verify(t.payapp, t.context, "decimal")) != g
        q = ty(rule_predict(t))
        if q != g:
            diff.append({"task_id": t.task_id, "gold": g, "rule_program": q})
    return {"gold_differs_from_float_rule": int(flt),
            "gold_differs_from_decimal_rule": int(dec),
            "rule_program_disagreements": diff}


def cue_seed_audit(a: list[Task], b: list[Task]) -> dict:
    """What differs between a v0.3 task and its v0.4 twin."""
    def lines(t):
        return [ln.model_dump() for ln in t.payapp.lines]
    return {
        "tasks_with_identical_schedule_lines":
            sum(1 for x, y in zip(a, b, strict=False) if lines(x) == lines(y)),
        "tasks_with_identical_g702_summary":
            sum(1 for x, y in zip(a, b, strict=False)
                if (x.payapp.completed_stored, x.payapp.less_retainage,
                    x.payapp.prior_payments, x.payapp.current_due)
                == (y.payapp.completed_stored, y.payapp.less_retainage,
                    y.payapp.prior_payments, y.payapp.current_due)),
        "g702_summaries_that_differ_and_are_half_cent_ties":
            sum(1 for x, y in zip(a, b, strict=False)
                if (x.payapp.less_retainage, x.payapp.current_due)
                != (y.payapp.less_retainage, y.payapp.current_due)
                and retainage_due(y.payapp.completed_stored,
                                  y.context.retainage_pct, "float")
                != retainage_due(y.payapp.completed_stored,
                                 y.context.retainage_pct, "decimal")),
        "clean_forms_with_every_applied_amount_positive":
            sum(1 for t in b if T.CO_EXCEEDED.value not in _types(t)
                and all(co.applied_amount > 0 for co in t.context.change_orders)),
        "clean_forms_for_co": sum(
            1 for t in b if T.CO_EXCEEDED.value not in _types(t)),
        "clean_forms_with_waiver_above_amount_due":
            sum(1 for t in b if T.WAIVER_MISSING.value not in _types(t)
                and t.context.waiver_amount > t.payapp.current_due),
        "clean_forms_with_waiver_equal_to_amount_due":
            sum(1 for t in b if T.WAIVER_MISSING.value not in _types(t)
                and t.context.waiver_amount == t.payapp.current_due),
        "clean_forms_for_waiver": sum(
            1 for t in b if T.WAIVER_MISSING.value not in _types(t)),
        "one_cent_injections": {
            "co_exceeded": sum(
                1 for t in b if T.CO_EXCEEDED.value in _types(t)
                and any(0 < round(co.applied_amount - co.approved_amount, 2) <= 0.01
                        for co in t.context.change_orders)),
            "waiver_missing": sum(
                1 for t in b if T.WAIVER_MISSING.value in _types(t)
                and 0 < round(t.payapp.current_due - t.context.waiver_amount, 2) <= 0.01),
        },
    }


FLOOR_METRICS = ("severity_weighted_recall", "precision",
                 "false_positives_per_task", "verdict_accuracy", "flag_rate")
FLOOR_ROWS = ("always_pass", "flag_all", "context_only",
              "cues_position_fixed", "cues_position_blind", "oracle")


# `cues_position_blind` with its two presence cues taken out: what is left
# of the position-blind cue floor when those two say nothing.
cues_blind_without_presence = F._cue_set(
    F._cue_dup_any, F._cue_pct_any, F._cue_negative_balance_any)


def _floors(tasks: list[Task], legacy_vacuous_precision: bool = False) -> dict:
    from plumb_forge.score import score_predictions, summarize

    fl = F.run_floors(tasks, 0, legacy_vacuous_precision)
    out = {k: {m: fl[k][m] for m in FLOOR_METRICS} for k in FLOOR_ROWS}
    s = summarize([score_predictions(t.expected, cues_blind_without_presence(t))
                   for t in tasks], legacy_vacuous_precision)
    out["cues_position_blind_without_presence_cues"] = {
        m: (None if s[m] is None else round(s[m], 6)) for m in FLOOR_METRICS}
    return out


def _block(tasks: list[Task], legacy_vacuous_precision: bool = False) -> dict:
    return {
        "presence_cues": presence_cues(tasks),
        "best_single_field_threshold_in_sample": {
            c.value: best_single_field_threshold(tasks, c)
            for c in (T.CO_EXCEEDED, T.WAIVER_MISSING)},
        "rule_comparison": rule_comparison(tasks),
        "floors": _floors(tasks, legacy_vacuous_precision),
        "rounding": rounding_audit(tasks),
    }


def build_report(v03: list[Task], v04: list[Task], prefix: int = 100,
                 legacy_vacuous_precision: bool = False) -> dict:
    blk3, blk4 = (_block(v03, legacy_vacuous_precision),
                  _block(v04, legacy_vacuous_precision))
    pc = blk4["presence_cues"]
    worst = max(abs(pc[c]["tpr_minus_fpr"]) for c in PRESENCE_CUES)
    return {
        "what": "Benchmark v0.4, the cue twin of v0.3: presence cues, "
                "single-field thresholds, pairing, rounding. Protocol and "
                "reading: docs/DECISIONS.md R13. Regenerate with `make v04`.",
        "benchmark_version": CUE_TWIN_VERSION,
        "benchmark": {
            "seed": v04[0].seed, "n": len(v04),
            "position_seed": v04[0].position_seed,
            "cue_seed": v04[0].cue_seed,
            "n_flag": sum(1 for t in v04 if t.expected.verdict == "FLAG"),
            "signature_digest_sha256": F.signature_digest(v04),
            "image_digest_sha256": F.image_digest(v04),
        },
        "pairing_with_v0.3": {**F.pairing_audit(v03, v04),
                              **cue_seed_audit(v03, v04)},
        "gold_figure_audit": F.gold_figure_audit(v04),
        "v0.3": blk3,
        "v0.4": blk4,
        "acceptance": {
            "bound_on_abs_tpr_minus_fpr": PRESENCE_J_BOUND,
            "worst_presence_cue_on_v0.4": round(worst, 4),
            "presence_cues_within_bound": worst <= PRESENCE_J_BOUND,
            "twin_of_v0.3": (
                F.pairing_audit(v03, v04)["same_task_ids_in_order"]
                and F.pairing_audit(v03, v04)[
                    "tasks_with_equal_gold_type_multiset"] == len(v04)),
            "rule_program_agrees_with_gold_on_every_task":
                not blk4["rounding"]["rule_program_disagreements"],
            "note": "the bound was written after a first look at the file",
        },
        # Cheap drift gate (eval/tests/test_cue_twin.py regenerates it).
        "prefix": {
            "n": prefix,
            "signature_digest_sha256": F.signature_digest(v04[:prefix]),
            "presence_cues": presence_cues(v04[:prefix]),
        },
    }
