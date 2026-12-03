"""Zero-shot language-model rows from stored run records (R10 protocol).

Everything here is recomputed from `raw_completion` strings and the task
files: parse, score, comparators on the same sample, paired contrasts with
bootstrap intervals, Holm adjustment, and the observed effort summed from
the records. No model is called.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from plumb_forge.schema import Task, Verdict
from plumb_forge.score import (
    score_located,
    score_predictions,
    summarize,
    summarize_located,
)
from plumb_forge.verify import verify

from . import floors as F
from . import recorder, rule_program, textpayload
from .gap import BOOT_SEED, RESAMPLES, row_arrays

SALT = "plumb-r10"
PLANNED = {"qwen2.5-0.5b-instruct-q4_k_m": 200,
           "qwen2.5-1.5b-instruct-q4_k_m": 100}
# docs/DECISIONS.md R12: one more model, on every task of both versions,
# under the R10 prompt, parse rule, decoding settings and sample order.
PLANNED_R12 = {"qwen2.5-3b-instruct-q4_k_m": 1000}
PLANNED = {**PLANNED, **PLANNED_R12}
# The Holm family a model's contrasts belong to: the protocol entry that
# declared the model. R11's adjusted p-values are not re-adjusted when a
# later entry adds a model.
PROTOCOL = {**{m: "R10" for m in PLANNED if m not in PLANNED_R12},
            **{m: "R12" for m in PLANNED_R12}}
FLOOR = "cues_position_blind"
COMPARATORS = ("always_pass", "flag_all", "cues_position_fixed",
               "cues_position_blind", "oracle")


def rule_predict(task: Task) -> Verdict:
    return rule_program.check_payload(textpayload.render_payload(task))


def _metrics(tasks: list[Task], preds: list[Verdict | None]) -> tuple[dict, list[dict]]:
    rows = [score_predictions(t.expected, p) for t, p in zip(tasks, preds)]
    loc = [score_located(t.expected, p) for t, p in zip(tasks, preds)]
    s, sl = summarize(rows), summarize_located(loc)
    m = {k: round(s[k], 4) for k in (
        "severity_weighted_recall", "high_recall", "precision",
        "false_positives_per_task", "verdict_accuracy", "flag_rate",
        "parse_rate")}
    m["n_emitted"] = int(s["n_emitted"])
    if not m["n_emitted"]:
        m["precision"] = None
    m.update({k: (None if v is None else round(v, 4)) for k, v in sl.items()})
    return m, rows


def exact_binomial_ci(k: int, n: int, level: float = 0.95) -> list[float]:
    """Clopper-Pearson interval for k successes in n trials, by bisection
    on the binomial tail. A percentile bootstrap of an all-zero column is
    [0, 0] and says nothing; this is the bound to read when k is 0."""
    a = (1 - level) / 2

    def tail_ge(p):  # P(X >= k)
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i)
                   for i in range(k, n + 1))

    def solve(f, target):  # f increasing in p
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(tail_ge, a)
    high = 1.0 if k == n else solve(
        lambda p: tail_ge(p) - math.comb(n, k) * p ** k * (1 - p) ** (n - k),
        1 - a)
    return [round(low, 4), round(high, 4)]


def _ci(x: np.ndarray) -> list[float]:
    return [round(float(np.percentile(x, 2.5)), 4),
            round(float(np.percentile(x, 97.5)), 4)]


def _boot(rows_a: list[dict], rows_b: list[dict] | None):
    """Bootstrap draws of (sw-recall, verdict accuracy) for rows_a, or of
    the paired difference a - b when rows_b is given."""
    ca, ta, va = row_arrays(rows_a)
    n = len(ca)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(RESAMPLES, n))

    def sw(c, t):
        den = t[idx].sum(1)
        return np.divide(c[idx].sum(1), den, out=np.ones(RESAMPLES), where=den > 0)

    a_sw, a_v = sw(ca, ta), va[idx].mean(1)
    if rows_b is None:
        return a_sw, a_v
    cb, tb, vb = row_arrays(rows_b)
    return a_sw - sw(cb, tb), a_v - vb[idx].mean(1)


def _p(d: np.ndarray) -> float:
    """Two-sided bootstrap p-value for 'difference = 0'."""
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def contrast(rows_a: list[dict], rows_b: list[dict]) -> dict:
    sa, sb = summarize(rows_a), summarize(rows_b)
    d_sw, d_v = _boot(rows_a, rows_b)
    return {
        "severity_weighted_recall": {
            "diff": round(sa["severity_weighted_recall"]
                          - sb["severity_weighted_recall"], 4),
            "ci95": _ci(d_sw), "p_boot": round(_p(d_sw), 4)},
        "verdict_accuracy": {
            "diff": round(sa["verdict_accuracy"] - sb["verdict_accuracy"], 4),
            "ci95": _ci(d_v), "p_boot": round(_p(d_v), 4)},
    }


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    order = sorted(ps, key=lambda k: ps[k])
    m, run, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = round(run, 4)
    return out


def effort(records: list[dict]) -> dict:
    out = {
        "calls": len(records),
        "wall_s": round(sum(r["wall_s"] for r in records), 1),
        "cpu_s": round(sum(r["cpu_s"] for r in records), 1),
        "prompt_tokens": sum(r["prompt_tokens"] for r in records),
        "completion_tokens": sum(r["completion_tokens"] for r in records),
        "gpu_s": 0, "usd": 0, "labels": 0,
        "how": "observed: summed from the run records (per-call wall clock "
               "and process CPU time of the generating process); model load "
               "time is not included",
    }
    # Records written from R12 on carry per-call UTC timestamps; R11's do not.
    stamped = [r for r in records if "started_at_utc" in r]
    if stamped:
        out["first_call_started_at_utc"] = min(
            r["started_at_utc"] for r in stamped)
        out["last_call_finished_at_utc"] = max(
            r["finished_at_utc"] for r in stamped)
        out["calls_with_timestamps"] = len(stamped)
    return out


def model_block(name: str, records: dict[str, dict], a: list[Task],
                b: list[Task]) -> dict:
    """Analysis for one model on the longest answered prefix."""
    ba, bb = {t.task_id: t for t in a}, {t.task_id: t for t in b}
    order = recorder.subset_order([t.task_id for t in a], SALT)
    n = recorder.complete_prefix(order, ba, bb, records)
    ids = order[:n]
    used, out = {}, {"planned_n": PLANNED.get(name), "n": n, "versions": {}}
    if n == 0:
        # Nothing answered on both versions yet: report the count, no metric.
        out["effort_all_recorded_calls"] = effort(list(records.values()))
        return out
    rows_by_v = {}
    for v, by in (("0.2", ba), ("0.3", bb)):
        tasks = [by[i] for i in ids]
        recs = [recorder.completion_for(t, records) for t in tasks]
        for r in recs:
            used[r["prompt_sha256"]] = r
        preds = [recorder.parse_completion(r["raw_completion"]) for r in recs]
        m, rows = _metrics(tasks, preds)
        s_sw, s_v = _boot(rows, None)
        m["ci95"] = {"severity_weighted_recall": _ci(s_sw),
                     "verdict_accuracy": _ci(s_v)}
        # Post hoc (R13 follow-up to the round-2 review): an exact interval
        # on a count, beside the bootstrap one, which is degenerate at 0.
        fl_rows = [r for r in rows if r["total"] > 0]
        k = sum(1 for r in fl_rows if r["caught"] > 0)
        m["flag_tasks_with_a_caught_exception"] = {
            "k": k, "n": len(fl_rows),
            "clopper_pearson_95": exact_binomial_ci(k, len(fl_rows))}
        # Post hoc (R13): does the output vary with the form at all, and
        # with the gold? Counted on the raw text, so the parse rule plays
        # no part. Corrects one sentence of R11.
        has_co = [any(e.type.value == "CO_EXCEEDED" for e in t.expected.exceptions)
                  for t in tasks]
        names = ['"CO_EXCEEDED"' in (r["raw_completion"] or "") for r in recs]
        m["post_hoc_output_dependence"] = {
            "distinct_raw_completions": len({r["raw_completion"] for r in recs}),
            "raw_text_names_co_exceeded": {
                "on_tasks_with_gold_co_exceeded":
                    [sum(1 for h, x in zip(has_co, names) if h and x), sum(has_co)],
                "on_tasks_without":
                    [sum(1 for h, x in zip(has_co, names) if not h and x),
                     len(has_co) - sum(has_co)]}}
        m["truncated_completions"] = sum(
            1 for r in recs if r["finish_reason"] != "stop")
        # Post hoc (R11), not the registered row: the same completions
        # with the out-of-vocabulary verdict string "FAIL" read as "FLAG".
        # Added after the completions were read; it shows how much of the
        # row the strict parse rule decides.
        lenient = [recorder.parse_completion(
            r["raw_completion"].replace('"verdict": "FAIL"', '"verdict": "FLAG"'))
            for r in recs]
        lm_, _ = _metrics(tasks, lenient)
        m["post_hoc_fail_read_as_flag"] = {
            "completions_with_verdict_FAIL": sum(
                1 for r in recs if '"verdict": "FAIL"' in r["raw_completion"]),
            **{k: lm_[k] for k in (
                "severity_weighted_recall", "precision", "verdict_accuracy",
                "located_recall", "parse_rate", "n_emitted", "flag_rate")}}
        comps, comp_rows = {}, {}
        fl = F.predictors(0)
        for cname in COMPARATORS:
            comps[cname], comp_rows[cname] = _metrics(
                tasks, [fl[cname](t) for t in tasks])
        comps["rule_program"], comp_rows["rule_program"] = _metrics(
            tasks, [rule_predict(t) for t in tasks])
        out["versions"]["v" + v] = {
            "n_flag": sum(1 for t in tasks if t.expected.exceptions),
            "model": m, "comparators": comps,
            "model_minus_" + FLOOR: contrast(rows, comp_rows[FLOOR]),
        }
        rows_by_v[v] = rows
    out["shortcut_gap_v0.2_minus_v0.3"] = contrast(rows_by_v["0.2"], rows_by_v["0.3"])
    out["tasks_whose_prompt_differs_between_versions"] = sum(
        1 for i in ids if textpayload.prompt_sha256(textpayload.messages(ba[i]))
        != textpayload.prompt_sha256(textpayload.messages(bb[i])))
    first = next(iter(used.values())) if used else None
    if first:
        out["run"] = {k: first[k] for k in (
            "model_id", "model_file_sha256", "model_file_bytes", "decoding",
            "runtime", "threads", "cpu", "gpu", "prompt_version")}
    out["effort_analysed_sample"] = effort(list(used.values()))
    out["effort_all_recorded_calls"] = effort(list(records.values()))
    out["sample_ids_sha256"] = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    return out


def _retainage_diag(t: Task) -> dict:
    """Post hoc (R11): added after the disagreements were seen, to say why
    each one happens. Exact product of line 2 and the retainage rate, the
    oracle's binary-float rounding of it, and the half-up rounding."""
    from decimal import ROUND_HALF_UP, Decimal
    c = Decimal(f"{t.payapp.completed_stored:.2f}")
    r = Decimal(f"{t.context.retainage_pct:.4f}")
    exact = c * r
    return {
        "completed_stored": str(c), "retainage_rate": str(r),
        "less_retainage_on_form": f"{t.payapp.less_retainage:.2f}",
        "exact_product": str(exact),
        "oracle_float_rounding": f"{round(t.payapp.completed_stored * t.context.retainage_pct, 2):.2f}",
        "half_up_rounding": str(exact.quantize(Decimal("0.01"), ROUND_HALF_UP)),
        "exact_half_cent_tie": (exact * 1000) % 10 == 5 and exact * 1000 == (exact * 1000).to_integral_value(),
    }


def rule_program_block(a: list[Task], b: list[Task]) -> dict:
    """The rule program on every task of both files, and every task where
    it and the oracle disagree on the multiset of exception types."""
    out = {}
    for v, tasks in (("0.2", a), ("0.3", b)):
        preds = [rule_predict(t) for t in tasks]
        m, _ = _metrics(tasks, preds)
        diff = []
        for t, p in zip(tasks, preds):
            g = sorted(e.type.value for e in verify(t.payapp, t.context).exceptions)
            q = sorted(e.type.value for e in p.exceptions)
            if g != q:
                diff.append({"task_id": t.task_id, "oracle": g, "rule_program": q,
                             "post_hoc_retainage_diagnostic": _retainage_diag(t)})
        m["n"] = len(tasks)
        m["disagreements_with_oracle"] = diff
        out["v" + v] = m
    return out


def thread_count_check(records: dict[str, dict]) -> dict:
    """Compare every committed one-thread record that overlaps the
    registered four-thread file. This is a reproducibility check, not a
    benchmark arm; the one-thread records are discarded by P3."""
    root = Path(__file__).resolve().parents[2]
    d = root / "docs" / "artifacts" / "lm_thread_check"
    paths = [d / "one_thread.discarded.jsonl", d / "one_thread.reanswered.jsonl"]
    if not all(p.exists() for p in paths):
        return {"available": False}
    one = []
    for p in paths:
        one.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())
    overlap = [r for r in one if r.get("prompt_sha256") in records]
    diff = [r for r in overlap
            if r.get("raw_completion")
            != records[r["prompt_sha256"]].get("raw_completion")]
    reanswered_path = d / "one_thread.reanswered.jsonl"
    reanswered = [json.loads(line) for line in reanswered_path.read_text().splitlines()
                  if line.strip()]
    re_diff = [r for r in reanswered
               if r.get("raw_completion")
               != records.get(r["prompt_sha256"], {}).get("raw_completion")]
    return {
        "available": True,
        "one_thread_records": len(one),
        "overlapping_registered_prompts": len(overlap),
        "differing_raw_completions": len(diff),
        "matching_raw_completions": len(overlap) - len(diff),
        "predeclared_reanswered_prompts": len(reanswered),
        "predeclared_reanswered_differing": len(re_diff),
        "note": "all overlapping one-thread records are compared; the smaller "
                "four-prompt count is the predeclared reanswered subset",
    }


def build_report(runs: dict[str, dict[str, dict]], a: list[Task],
                 b: list[Task]) -> dict:
    models = {name: model_block(name, recs, a, b) for name, recs in runs.items()}
    fam: dict[str, dict[str, float]] = {"R10": {}, "R12": {}}
    for name, blk in models.items():
        if not blk["n"]:
            continue
        ps = fam[PROTOCOL.get(name, "R10")]
        for v, vb in blk["versions"].items():
            for metric, c in vb["model_minus_" + FLOOR].items():
                ps[f"{name}|{v}|minus_floor|{metric}"] = c["p_boot"]
        for metric, c in blk["shortcut_gap_v0.2_minus_v0.3"].items():
            ps[f"{name}|gap|{metric}"] = c["p_boot"]
    ps = fam["R10"]
    order = recorder.subset_order([t.task_id for t in a], SALT)
    return {
        "what": "Zero-shot open-weights language-model rows on the text "
                "track of benchmark v0.2 and v0.3, recomputed from the raw "
                "completions in docs/artifacts/lm_zero_shot/. Protocol: "
                "docs/DECISIONS.md 2026-12-02 (R10); result entry R11. "
                "Regenerate with `make lm-row`.",
        "prompt_version": textpayload.PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(
            textpayload.system_prompt().encode()).hexdigest(),
        "sample": {"order": f"sha256('{SALT}:' + task_id)",
                   "order_sha256": hashlib.sha256(
                       "\n".join(order).encode()).hexdigest(),
                   "rule": "longest prefix answered on both versions; the "
                           "run was ended by a clock (R10, decision 5)"},
        "bootstrap": {"unit": "task", "resamples": RESAMPLES, "seed": BOOT_SEED,
                      "interval": "percentile 95%"},
        "floor": FLOOR,
        "models": models,
        "holm": {"family_size": len(ps), "p_boot": ps, "p_holm": holm(ps),
                 "note": "p_boot has resolution 2/resamples; 0.0 means "
                         "below it"},
        **({"holm_r12": {
            "family_size": len(fam["R12"]), "p_boot": fam["R12"],
            "p_holm": holm(fam["R12"]),
            "note": "the contrasts of the model declared in "
                    "docs/DECISIONS.md R12, adjusted as their own family; "
                    "the R10 family above is not re-adjusted"}}
           if fam["R12"] else {}),
        "thread_count_check": thread_count_check(
            runs.get("qwen2.5-3b-instruct-q4_k_m", {})),
        "rule_program_full_benchmark": rule_program_block(a, b),
    }
