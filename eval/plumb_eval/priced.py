"""Priced re-scoring of existing predictors: dollars and reviewer hours.

This is additive deterministic re-scoring.  It does not change any registered
metric, exception taxonomy, floor, seed, or Holm family.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import numpy as np
from plumb_forge.priced import misstatement_usd
from plumb_forge.schema import ExceptionType as T
from plumb_forge.schema import Task
from plumb_forge.score import missed_exceptions, score_predictions

from . import floors as F
from . import lmrow, recorder, trained
from .gap import benchmark_pair, committed_digests

MINUTES_PRIMARY = 15
WAGE_PRIMARY = 55.28
WAGE_SENSITIVITY = 40.23
BOOT_RESAMPLES = 10_000
BOOT_SEED = 11

INPUTS = {
    "reviewer_wage_usd_per_hour": {
        "value": WAGE_PRIMARY,
        "status": "sourced",
        "provenance": "bls_ooh_page_observed_via_read_only_text_mirror",
        "reference_period": "May 2025",
        "url": "https://www.bls.gov/ooh/management/construction-managers.htm",
        "accessed": "2026-12-10",
        "note": "Quick Facts showed $114,990 per year / $55.28 per hour; direct www.bls.gov HTTPS from the cloud VM returned HTTP 403, so content was observed through r.jina.ai text rendering of the exact public URL",
    },
    "reviewer_wage_sensitivity_usd_per_hour": {
        "value": WAGE_SENSITIVITY,
        "status": "sourced",
        "provenance": "bls_ooh_page_observed_via_read_only_text_mirror",
        "reference_period": "May 2025",
        "url": "https://www.bls.gov/ooh/business-and-financial/accountants-and-auditors.htm",
        "accessed": "2026-12-10",
        "note": "Quick Facts showed $83,680 per year / $40.23 per hour; direct www.bls.gov HTTPS from the cloud VM returned HTTP 403, so content was observed through r.jina.ai text rendering of the exact public URL",
    },
    "minutes_to_clear_one_false_exception": {
        "value": MINUTES_PRIMARY,
        "sensitivity": [5, 30],
        "status": "assumed",
        "provenance": "assumed",
        "note": "No public per-exception figure was found; vendor review-time marketing is context only",
    },
    "misstated_amount_per_exception": {
        "value": "derived from task fields",
        "status": "assumed",
        "provenance": "synthetic generator injection magnitudes",
    },
}


def _task_priced_row(task: Task, verdict) -> dict[str, Any]:
    missed = missed_exceptions(task.expected, verdict)
    loss = sum(
        (misstatement_usd(task, e) for e in missed if e.type is not T.WAIVER_MISSING),
        Decimal("0"),
    )
    unwaived = sum(
        (misstatement_usd(task, e) for e in missed if e.type is T.WAIVER_MISSING),
        Decimal("0"),
    )
    row = score_predictions(task.expected, verdict)
    by_type: dict[str, Decimal] = {}
    counts: dict[str, int] = {}
    for e in missed:
        if e.type is T.WAIVER_MISSING:
            continue
        by_type[e.type.value] = by_type.get(e.type.value, Decimal("0")) + misstatement_usd(task, e)
        counts[e.type.value] = counts.get(e.type.value, 0) + 1
    return {
        "missed_usd": float(loss),
        "unwaived_usd": float(unwaived),
        "fp": float(row["fp"]),
        "gold_flag": 1.0 if row["total"] > 0 else 0.0,
        "pred_flag": 1.0 if bool(row["parsed"] and row["emitted"] > 0) else 0.0,
        "by_type": {k: float(v) for k, v in by_type.items()},
        "type_counts": counts,
    }


def mean_seed_rows(seed_rows: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Average same-task priced rows across completed model seeds."""
    if not seed_rows:
        return []
    n = len(seed_rows[0])
    if any(len(rows) != n for rows in seed_rows):
        raise ValueError("seed row lengths differ")
    out = []
    for i in range(n):
        merged: dict[str, Any] = {}
        for key in ("missed_usd", "unwaived_usd", "fp", "gold_flag", "pred_flag"):
            merged[key] = float(np.mean([rows[i][key] for rows in seed_rows]))
        types = sorted({k for rows in seed_rows for k in rows[i]["by_type"]})
        merged["by_type"] = {
            k: float(np.mean([rows[i]["by_type"].get(k, 0.0) for rows in seed_rows])) for k in types
        }
        counts = sorted({k for rows in seed_rows for k in rows[i]["type_counts"]})
        merged["type_counts"] = {
            k: float(np.mean([rows[i]["type_counts"].get(k, 0) for rows in seed_rows])) for k in counts
        }
        out.append(merged)
    return out


def summarize_priced(per_task: list[dict], minutes: int = MINUTES_PRIMARY, wage: float = WAGE_PRIMARY) -> dict:
    if not per_task:
        raise ValueError("no priced rows")
    n = len(per_task)
    for r in per_task:
        r["review_hours"] = r["fp"] * minutes / 60.0
        r["held_clean"] = 1.0 if (not r["gold_flag"] and r["pred_flag"]) else 0.0
        r["passed_flag"] = 1.0 if (r["gold_flag"] and not r["pred_flag"]) else 0.0
    metrics = ("missed_usd", "unwaived_usd", "fp", "review_hours")
    arrays = {k: np.array([r[k] for r in per_task], dtype=float) for k in metrics}
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(BOOT_RESAMPLES, n))
    out: dict[str, Any] = {
        "n": n,
        "resamples": BOOT_RESAMPLES,
        "seed": BOOT_SEED,
        "minutes_per_false_exception": minutes,
        "wage_usd_per_hour": wage,
    }
    names = {
        "missed_usd": "missed_usd_per_form",
        "unwaived_usd": "unwaived_usd_per_form",
        "fp": "false_exceptions_per_form",
        "review_hours": "review_hours_per_form",
    }
    for key, public in names.items():
        vals = arrays[key][idx].mean(axis=1)
        out[public] = float(arrays[key].mean())
        out[public + "_ci95"] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    # These two are conditional shares, not means over all forms: clean forms
    # held among PASS-gold forms, and FLAG-gold forms passed among FLAG-gold
    # forms.  Bootstrap the ratio of resampled sums so the conditioning set is
    # resampled with the tasks.
    gold = np.array([r["gold_flag"] for r in per_task], dtype=float)
    held = np.array([r["held_clean"] for r in per_task], dtype=float)
    passed = np.array([r["passed_flag"] for r in per_task], dtype=float)
    for num, den, public in (
        (held, 1.0 - gold, "held_clean_rate"),
        (passed, gold, "passed_flag_rate"),
    ):
        denom = float(den.sum())
        if denom == 0:
            out[public] = None
            out[public + "_ci95"] = [None, None]
            continue
        vals_num = num[idx].mean(axis=1)
        vals_den = den[idx].mean(axis=1)
        vals = np.divide(vals_num, vals_den, out=np.full(BOOT_RESAMPLES, np.nan), where=vals_den > 0)
        out[public] = float(num.sum() / denom)
        out[public + "_ci95"] = [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]
    out["review_usd_per_form"] = out["review_hours_per_form"] * wage
    out["review_usd_per_form_ci95"] = [x * wage for x in out["review_hours_per_form_ci95"]]
    # Sensitivity inputs are linear in the same false-positive count, so the
    # point and interval are exact rescalings rather than a second bootstrap.
    out["sensitivity"] = {
        "minutes_5": {
            "review_hours_per_form": out["review_hours_per_form"] * 5 / minutes,
            "review_hours_per_form_ci95": [x * 5 / minutes for x in out["review_hours_per_form_ci95"]],
            "review_usd_per_form": out["review_usd_per_form"] * 5 / minutes,
            "review_usd_per_form_ci95": [x * 5 / minutes for x in out["review_usd_per_form_ci95"]],
        },
        "minutes_30": {
            "review_hours_per_form": out["review_hours_per_form"] * 30 / minutes,
            "review_hours_per_form_ci95": [x * 30 / minutes for x in out["review_hours_per_form_ci95"]],
            "review_usd_per_form": out["review_usd_per_form"] * 30 / minutes,
            "review_usd_per_form_ci95": [x * 30 / minutes for x in out["review_usd_per_form_ci95"]],
        },
        "wage_40_23_at_primary_minutes": {
            "review_usd_per_form": out["review_hours_per_form"] * WAGE_SENSITIVITY,
            "review_usd_per_form_ci95": [x * WAGE_SENSITIVITY for x in out["review_hours_per_form_ci95"]],
        },
    }
    types = sorted({k for r in per_task for k in r["by_type"]})
    out["per_type"] = {}
    for ty in types:
        arr = np.array([r["by_type"].get(ty, 0.0) for r in per_task], dtype=float)
        cnt = np.array([r["type_counts"].get(ty, 0) for r in per_task], dtype=float)
        out["per_type"][ty] = {
            "missed_usd_per_form": float(arr.mean()),
            "missed_exceptions_per_form": float(cnt.mean()),
        }
    return out


def priced_rows(tasks: list[Task], predict: Callable[[Task], object], minutes: int = MINUTES_PRIMARY, wage: float = WAGE_PRIMARY) -> dict:
    return summarize_priced([_task_priced_row(t, predict(t)) for t in tasks], minutes, wage)


def _priced_oracle(tasks: list[Task]) -> dict:
    return priced_rows(tasks, F.oracle)


def _lm_predictions(tasks: list[Task], records: dict[str, dict]) -> list:
    recs = [cast(dict, recorder.completion_for(t, records)) for t in tasks]
    return [recorder.parse_completion(r["raw_completion"]) for r in recs]


def build_report(data_dir: str | Path) -> dict:
    data_dir = Path(data_dir)
    v02, v03 = benchmark_pair(data_dir, expect=committed_digests())
    # Importing the script helper would duplicate little, but scripts are not
    # packages; keep the same cached-file validation path explicit here.
    import sys
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.v04_audit import v04_tasks  # noqa: PLC0415

    files = {"v0.2": v02, "v0.3": v03, "v0.4": v04_tasks(Path(data_dir))}
    rows: dict[str, dict] = {}
    for version, tasks in files.items():
        rows[version] = {}
        for name, pred in F.predictors(0).items():
            rows[version][name] = priced_rows(tasks, pred)
        rows[version]["rule_program"] = priced_rows(tasks, lmrow.rule_predict)

        run_data = trained.load_runs()
        for (arch, train), d in sorted(run_data.items()):
            if version == "v0.4":
                continue  # the R8 baseline was trained/scored only on v0.2/v0.3
            seed_rows = []
            for run in d["runs"]:
                masks = run["predicted_type_mask"][version]
                seed_rows.append([_task_priced_row(t, trained.mask_to_verdict(m)) for t, m in zip(tasks, masks, strict=False)])
            rows[version][f"trained|{arch}|{train}"] = summarize_priced(mean_seed_rows(seed_rows))

    # LM rows live on the R10/R11 sample prefixes of v0.2/v0.3, not on the
    # complete files.  Their n stays explicit in the artifact.
    art = Path(__file__).resolve().parents[2] / "docs" / "artifacts" / "lm_zero_shot"
    lm_rows: dict[str, dict] = {}
    for p in sorted(art.glob("completions.*.jsonl")):
        model = p.name[len("completions."):-len(".jsonl")]
        records = recorder.load_records(p)
        for version, tasks in (("v0.2", v02), ("v0.3", v03)):
            by_id = {t.task_id: t for t in tasks}
            order = recorder.subset_order([t.task_id for t in tasks], lmrow.SALT)
            other = v03 if version == "v0.2" else v02
            other_by_id = {t.task_id: t for t in other}
            n = recorder.complete_prefix(order, by_id, other_by_id, records)
            subset = [by_id[i] for i in order[:n]]
            if not subset:
                continue
            lm_rows[f"{model}|{version}"] = summarize_priced(
                [_task_priced_row(t, pred) for t, pred in zip(subset, _lm_predictions(subset, records), strict=False)]
            )

    return {
        "schema": "plumb.priced/1",
        "input_provenance_gate": (
            "BLS wage pages were re-opened on 2026-12-10 through r.jina.ai text "
            "rendering of the exact public URLs after direct www.bls.gov HTTPS "
            "from the cloud VM returned HTTP 403; wage inputs are sourced through "
            "that access path, while AIA/vendor context pages were not re-verified"
        ),
        "inputs": INPUTS,
        "files": {
            "v0.2": {"n": len(v02), "benchmark_version": "0.2"},
            "v0.3": {"n": len(v03), "benchmark_version": "0.3"},
            "v0.4": {"n": len(files["v0.4"]), "benchmark_version": "0.4"},
        },
        "rows": rows,
        "lm_rows": lm_rows,
        "not_priceable": {
            "path_a": "committed rows store aggregate weights/counts, not per-task exception identities; never imputed",
            "7b_extract": "committed eval rows are gitignored/absent; Round 3c evidence is unavailable; never imputed",
        },
        "boundary": "synthetic injection magnitudes, not real-world loss estimates; waiver amounts are lien exposure and excluded from missed_usd_per_form",
    }
