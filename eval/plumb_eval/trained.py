"""Re-score and aggregate the locally trained baseline. numpy only: no torch.

The training script (`eval/scripts/trained_baseline.py train`) stores, per
run, the predicted exception-type set for every benchmark task as a bitmask.
This module turns those stored predictions back into verdicts, scores them
with the benchmark scorer against freshly verified gold, and aggregates over
model seeds. Nothing here retrains, so the published table can be checked on
a machine without torch.

Protocol: docs/DECISIONS.md, 2026-12-02 (R8). Interval: two-level percentile
bootstrap that resamples model seeds and tasks, 10,000 resamples, numpy
seed 11.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from plumb_forge.schema import HISTORICAL_EXCEPTION_TYPES, Exception_, Task, Verdict
from plumb_forge.score import score_predictions, summarize
from plumb_forge.stats import seed_task_bootstrap_interval
from plumb_forge.verify import _SEV
from plumb_forge.version import BENCHMARK_VERSION, POSITION_TWIN_VERSION

from . import floors as F
from .gap import BOOT_SEED, LINE_TYPES, RESAMPLES, excludes_zero, row_arrays

TYPES = list(HISTORICAL_EXCEPTION_TYPES)
ARCHS = ("pos", "nopos")
TRAINS = ("fixed", "random")
VERSIONS = (BENCHMARK_VERSION, POSITION_TWIN_VERSION)
ART = Path(__file__).resolve().parents[2] / "docs" / "artifacts" / "trained_baseline"


def mask_to_verdict(mask: int) -> Verdict:
    excs = [Exception_(type=ty, severity=_SEV[ty], line="", observed="",
                       corrected="", citation="", correction="")
            for j, ty in enumerate(TYPES) if mask >> j & 1]
    return Verdict(verdict="FLAG" if excs else "PASS", exceptions=excs)


def verdict_to_mask(v: Verdict) -> int:
    return sum(1 << TYPES.index(ty) for ty in {e.type for e in v.exceptions})


def score_masks(tasks: list[Task], masks: list[int]) -> list[dict]:
    if len(masks) != len(tasks):
        raise ValueError(f"{len(masks)} predictions for {len(tasks)} tasks")
    return [score_predictions(t.expected, mask_to_verdict(m))
            for t, m in zip(tasks, masks, strict=False)]


def _ci(x) -> list[float]:
    return [round(float(np.percentile(x, 2.5)), 4),
            round(float(np.percentile(x, 97.5)), 4)]


def _r(x) -> float:
    return round(float(x), 4)


def _stats(x: np.ndarray) -> dict:
    return {"mean": _r(x.mean()), "sd": _r(x.std(ddof=1)) if len(x) > 1 else None,
            "min": _r(x.min()), "max": _r(x.max())}


def _swr(c, t, si, ti):
    return c[si].sum(0)[ti].sum() / t[si].sum(0)[ti].sum()


def load_runs(art: Path = ART) -> dict:
    """{(arch, train): runs-file dict}; every cell must be present."""
    out = {}
    for arch in ARCHS:
        for tr in TRAINS:
            p = art / f"runs-{arch}-{tr}.json"
            d = json.loads(p.read_text())
            if (d["arch"], d["train"]) != (arch, tr) or d["types"] != [t.value for t in TYPES]:
                raise ValueError(f"{p}: wrong cell or type order")
            out[arch, tr] = d
    return out


def aggregate(tasks: dict[str, list[Task]], runs: dict, data: dict,
              floors_json: dict,
              legacy_vacuous_precision: bool = False) -> dict:
    """`tasks` maps version -> task list (gold already verified)."""
    rng = np.random.default_rng(BOOT_SEED)
    n = len(tasks[BENCHMARK_VERSION])
    gold_masks = {v: np.array([verdict_to_mask(t.expected) for t in tasks[v]])
                  for v in VERSIONS}
    best = {BENCHMARK_VERSION: floors_json["best_cheap_floor"]["predictor"],
            POSITION_TWIN_VERSION:
                floors_json["v" + POSITION_TWIN_VERSION]["best_cheap_floor"]["predictor"]}
    floor_v = {}
    for v in VERSIONS:
        rows = [score_predictions(t.expected, F.predictors(0)[best[v]](t))
                for t in tasks[v]]
        floor_v[v] = row_arrays(rows)[2]
    flag_all_v = {v: (row_arrays([score_predictions(t.expected, F.flag_all(t))
                                  for t in tasks[v]])[2]) for v in VERSIONS}

    C, T, V = {}, {}, {}
    cells, seeds_of = {}, {}
    for (arch, tr), d in runs.items():
        seeds = [r["seed"] for r in d["runs"]]
        if seeds != sorted(set(seeds)):
            raise ValueError(f"{arch}/{tr}: duplicate or unsorted seeds")
        seeds_of[arch, tr] = seeds
        for v in VERSIONS:
            c, t, vv, summ, masks = [], [], [], [], []
            for r in d["runs"]:
                m = r["predicted_type_mask"]["v" + v]
                rows = score_masks(tasks[v], m)
                a = row_arrays(rows)
                c.append(a[0])
                t.append(a[1])
                vv.append(a[2])
                summ.append(summarize(rows, legacy_vacuous_precision))
                masks.append(m)
            c, t, vv = np.array(c), np.array(t), np.array(vv)
            C[arch, tr, v], T[arch, tr, v], V[arch, tr, v] = c, t, vv
            M = np.array(masks)
            S = len(seeds)
            lt = {}
            for ty in LINE_TYPES:
                j = TYPES.index(ty)
                g = (gold_masks[v] >> j & 1).astype(bool)
                rec = ((M >> j & 1).astype(bool) & g).sum(1) / g.sum()
                lt[ty.value] = {**_stats(rec), "n_gold": int(g.sum())}
            sw = c.sum(1) / t.sum(1)
            emitted = np.array([[bin(x).count("1") for x in row] for row in M])
            cells[f"{arch}|{tr}|v{v}"] = {
                "n_seeds": S, "n_tasks": n,
                "severity_weighted_recall": _stats(sw),
                "verdict_accuracy": _stats(vv.mean(1)),
                "high_recall_mean": _r(np.mean([s["high_recall"] for s in summ])),
                "precision_mean": (None if any(s["precision"] is None for s in summ)
                                   else _r(np.mean([s["precision"] for s in summ]))),
                "false_positives_per_task_mean":
                    _r(np.mean([s["false_positives_per_task"] for s in summ])),
                "flag_rate_mean": _r(np.mean([s["flag_rate"] for s in summ])),
                "parse_rate": 1.0,
                "emitted_types_per_task_histogram_all_seeds":
                    {str(k): int((emitted == k).sum())
                     for k in sorted(set(emitted.ravel().tolist()))},
                "line_type_recall": lt,
                "verdict_accuracy_minus_flag_all_ci95": seed_task_bootstrap_interval(
                    lambda si, ti, _, vv=vv, v=v: vv[si].mean(0)[ti].mean()
                    - flag_all_v[v][ti].mean(), S, n, rng),
                "best_cheap_floor": best[v],
                "verdict_accuracy_minus_best_cheap_floor": _r(
                    vv.mean() - floor_v[v].mean()),
                "verdict_accuracy_minus_best_cheap_floor_ci95": seed_task_bootstrap_interval(
                    lambda si, ti, _, vv=vv, v=v: vv[si].mean(0)[ti].mean()
                    - floor_v[v][ti].mean(), S, n, rng),
            }

    a, b = VERSIONS
    gaps = {}
    for (arch, tr) in runs:
        c0, t0, v0 = C[arch, tr, a], T[arch, tr, a], V[arch, tr, a]
        c1, t1, v1 = C[arch, tr, b], T[arch, tr, b], V[arch, tr, b]
        S = len(c0)
        g = c0.sum(1) / t0.sum(1) - c1.sum(1) / t1.sum(1)
        gv = v0.mean(1) - v1.mean(1)
        gaps[f"{arch}|{tr}"] = {
            "severity_weighted_recall": {
                "gap_per_seed": [_r(x) for x in g], **_stats(g),
                "ci95_seed_and_task": seed_task_bootstrap_interval(
                    lambda si, ti, _, c0=c0, t0=t0, c1=c1, t1=t1: _swr(c0, t0, si, ti) - _swr(c1, t1, si, ti),
                    S, n, rng)},
            "verdict_accuracy": {
                **_stats(gv),
                "ci95_seed_and_task": seed_task_bootstrap_interval(
                    lambda si, ti, _, v0=v0, v1=v1: v0[si].mean(0)[ti].mean()
                    - v1[si].mean(0)[ti].mean(), S, n, rng)},
        }

    contrasts = {}
    for arch in ARCHS:
        for v in VERSIONS:
            ca, ta, va = C[arch, "random", v], T[arch, "random", v], V[arch, "random", v]
            cb, tb, vb = C[arch, "fixed", v], T[arch, "fixed", v], V[arch, "fixed", v]
            S = len(ca)

            def f(si, ti, r, ca=ca, ta=ta, cb=cb, tb=tb):
                sj = r.integers(0, len(cb), len(cb))
                return _swr(ca, ta, si, ti) - _swr(cb, tb, sj, ti)

            def fv(si, ti, r, va=va, vb=vb):
                sj = r.integers(0, len(vb), len(vb))
                return va[si].mean(0)[ti].mean() - vb[sj].mean(0)[ti].mean()
            contrasts[f"{arch}|random-train minus fixed-train|v{v}"] = {
                "severity_weighted_recall": {
                    "diff": _r((ca.sum(1) / ta.sum(1)).mean()
                               - (cb.sum(1) / tb.sum(1)).mean()),
                    "ci95_seed_and_task": seed_task_bootstrap_interval(f, S, n, rng)},
                "verdict_accuracy": {
                    "diff": _r(va.mean() - vb.mean()),
                    "ci95_seed_and_task": seed_task_bootstrap_interval(fv, S, n, rng)},
            }

    def gci(arch, tr):
        return gaps[f"{arch}|{tr}"]["severity_weighted_recall"]["ci95_seed_and_task"]

    k2 = contrasts[f"pos|random-train minus fixed-train|v{a}"]["severity_weighted_recall"]
    k3 = contrasts[f"pos|random-train minus fixed-train|v{b}"]["severity_weighted_recall"]
    reading = {
        "pos_fixed_gap_interval_excludes_zero": excludes_zero(gci("pos", "fixed")),
        "pos_random_gap_interval_includes_zero": not excludes_zero(gci("pos", "random")),
        "nopos_gap_intervals_include_zero": [not excludes_zero(gci("nopos", tr))
                                             for tr in TRAINS],
        "v02_and_v03_order_the_two_pos_arms_oppositely_both_intervals_excluding_zero":
            excludes_zero(k2["ci95_seed_and_task"]) and excludes_zero(k3["ci95_seed_and_task"])
            and (k2["diff"] > 0) != (k3["diff"] > 0),
    }
    reading["probe_result_replicates"] = (
        reading["pos_fixed_gap_interval_excludes_zero"]
        and reading["pos_random_gap_interval_includes_zero"])

    per_run = [r for d in runs.values() for r in d["runs"]]
    effort = {
        "observed": True,
        "n_runs": len(per_run),
        "parameters_per_model": sorted({r["parameters"] for r in per_run}),
        "optimizer_steps_per_run": sorted({r["steps"] for r in per_run}),
        "train_examples_per_run": data["files"]["train_fixed"]["n"],
        "cpu_s_training_and_inference_sum": _r(sum(r["cpu_s"] for r in per_run)),
        "cpu_s_per_run": _stats(np.array([r["cpu_s"] for r in per_run])),
        "wall_s_per_run": _stats(np.array([r["wall_s"] for r in per_run])),
        "process_cpu_user_plus_sys_s_sum": _r(sum(
            d["effort"]["cpu_user_s"] + d["effort"]["cpu_sys_s"] for d in runs.values())),
        "process_wall_s": {f"{k[0]}|{k[1]}": d["effort"]["wall_s"] for k, d in runs.items()},
        "processes_ran_concurrently": True,
        "max_rss_mb": max(d["effort"]["max_rss_mb"] for d in runs.values()),
        "threads_per_process": sorted({d["effort"]["threads"] for d in runs.values()}),
        "gpu_seconds": 0, "external_cost_usd": 0, "model_api_calls": 0,
        "human_label_hours": 0,
        "hardware": sorted({d["effort"]["hardware"] for d in runs.values()}),
        "loadavg_1m_at_start": {f"{k[0]}|{k[1]}": d["effort"]["loadavg_start"][0]
                                for k, d in runs.items()},
        "torch": sorted({d["torch"] for d in runs.values()}),
        "data_generation": data["effort"],
    }
    return {
        "what": "Locally trained tabular-transformer baseline, 10 model seeds "
                "per cell, scored on benchmark v0.2 and its position twin "
                "v0.3. Re-scored from stored predictions with numpy only "
                "(`make trained-baseline`). Not a language model. Protocol: "
                "docs/DECISIONS.md 2026-12-02 (R8).",
        "benchmark_versions": list(VERSIONS),
        "recipe": next(iter(runs.values()))["recipe"],
        "arms": {"pos": "learned front and back line-position embeddings",
                 "nopos": "no position input (permutation-invariant control)"},
        "training_files": {"fixed": data["files"]["train_fixed"],
                           "random": data["files"]["train_random"]},
        "benchmark_files": {"v" + a: data["files"]["benchmark_v" + a],
                            "v" + b: data["files"]["benchmark_v" + b]},
        "contamination": data["contamination"],
        "seeds": {f"{k[0]}|{k[1]}": v for k, v in seeds_of.items()},
        "bootstrap": {"units": ["model seed", "task"], "resamples": RESAMPLES,
                      "seed": BOOT_SEED, "interval": "percentile 95%"},
        "cells": cells,
        "shortcut_gap_v0.2_minus_v0.3": gaps,
        "contrasts": contrasts,
        "reading": reading,
        "effort": effort,
    }
