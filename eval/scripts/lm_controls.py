#!/usr/bin/env python3
"""Answer-independent controls and the R15 pilot -> docs/LM_CONTROLS.json.

  cd eval && uv run python scripts/lm_controls.py report [--check]
      re-parse the committed raw completions (docs/artifacts/lm_zero_shot,
      docs/artifacts/lm_pilot) and compute the controls of
      docs/DECISIONS.md R15 A and the pilot cells of R15 D.
  cd eval && uv run python scripts/lm_controls.py select-constants
      recompute the train-split constants; exits 1 if they are not the
      ones in plumb_eval/controls.py.

No model, no network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "eval" / "scripts"))

from plumb_forge.schema import Task  # noqa: E402
from plumb_forge.stats import rounded_percentile_ci  # noqa: E402
from v04_audit import v04_tasks  # noqa: E402

from plumb_eval import controls, gap, lmrow, pilot, recorder, textpayload  # noqa: E402

ZS = ROOT / "docs" / "artifacts" / "lm_zero_shot"
PL = ROOT / "docs" / "artifacts" / "lm_pilot"
POST_HOC = ("post hoc: added by docs/DECISIONS.md R15 after the completions "
            "were read; printed beside the registered row, in no registered "
            "Holm family")


def registered_rows(runs: dict, a: list[Task], b: list[Task]) -> dict:
    ba, bb = {t.task_id: t for t in a}, {t.task_id: t for t in b}
    order = recorder.subset_order([t.task_id for t in a], lmrow.SALT)
    out = {}
    for name, records in runs.items():
        n = recorder.complete_prefix(order, ba, bb, records)
        blk = {"protocol": lmrow.PROTOCOL.get(name, "R10"), "n": n,
               "label": POST_HOC, "versions": {}}
        ps = {}
        for v, by in (("0.2", ba), ("0.3", bb)):
            if not n:
                break
            tasks = [by[i] for i in order[:n]]
            preds = [recorder.parse_completion(
                recorder.completion_for(t, records)["raw_completion"])
                for t in tasks]
            cb = controls.control_block(tasks, preds)
            blk["versions"]["v" + v] = cb
            for metric in ("severity_weighted_recall", "verdict_accuracy"):
                ps[f"v{v}|shuffled|{metric}"] = cb["shuffled"][metric]["p_one_sided"]
        blk["holm_shuffled"] = {"family_size": len(ps), "p": ps,
                                "p_holm": controls.holm(ps)}
        out[name] = blk
    return out


def cell(tasks: list[Task], recs: list[dict]) -> dict:
    preds = [recorder.parse_completion(r["raw_completion"]) for r in recs]
    cb = controls.control_block(tasks, preds)
    _, rows = lmrow._metrics(tasks, preds)
    fl = lmrow.F.predictors(0)
    comps = {}
    for cname, fn in ((lmrow.FLOOR, fl[lmrow.FLOOR]),
                      ("rule_program", lmrow.rule_predict)):
        m, c_rows = lmrow._metrics(tasks, [fn(t) for t in tasks])
        comps[cname] = {k: m[k] for k in controls.KEYS}
        if cname == lmrow.FLOOR:
            comps[cname]["model_minus_floor"] = lmrow.contrast(rows, c_rows)
    s_sw, s_v = lmrow.row_bootstrap(rows, None)
    cb["model"]["ci95"] = {"severity_weighted_recall": rounded_percentile_ci(s_sw),
                           "verdict_accuracy": rounded_percentile_ci(s_v)}
    cb["model"]["distinct_raw_completions"] = len(
        {r["raw_completion"] for r in recs})
    cb["model"]["truncated_completions"] = sum(
        1 for r in recs if r["finish_reason"] != "stop")
    cb["comparators"] = comps
    return cb


def pilot_block(by_version: dict, zs_runs: dict, records_dir: Path) -> dict:
    out = {"label": "pilot (docs/DECISIONS.md R15 D): descriptive, not a "
                    "benchmark row, in no earlier Holm family",
           "planned_n": pilot.N, "minimum_n": pilot.MIN_N,
           "sample": f"first n ids of sha256('{pilot.SALT}:' + task_id)",
           "system_prompt_sha256": {
               "text-v1": hashlib.sha256(
                   textpayload.system_prompt().encode()).hexdigest(),
               "text-v2": hashlib.sha256(
                   textpayload.system_prompt_v2().encode()).hexdigest()},
           "runs": {}, "cells": {}}
    ps, n_ref = {}, 0
    for run, spec in pilot.RUNS.items():
        p = records_dir / f"completions.{run}.jsonl"
        if not p.exists():
            out["runs"][run] = {"status": "no records"}
            continue
        records = recorder.load_records(p)
        want = pilot.MODELS[spec["model"]]
        first = next(iter(records.values()))
        if (first["model_file_sha256"] != want["model_file_sha256"]
                or first["model_file_bytes"] != want["model_file_bytes"]
                or first["model_id"] != want["model_id"]):
            raise recorder.RecordError(f"{p}: not the registered model file")
        n = pilot.complete_prefix(run, by_version, records)
        rb = {"model": spec["model"], "prompt_version": spec["prompt_version"],
              "versions": list(spec["versions"]), "n": n,
              "status": ("complete" if n == pilot.N else
                         "stopped by the clock" if n >= pilot.MIN_N else
                         "below the pilot minimum; no reading"),
              "run": {k: first[k] for k in (
                  "model_id", "model_file_sha256", "model_file_bytes",
                  "decoding", "runtime", "threads", "cpu", "gpu")},
              "effort_all_recorded_calls": lmrow.effort(list(records.values()))}
        out["runs"][run] = rb
        if n < pilot.MIN_N:
            continue
        n_ref = max(n_ref, n)
        for v in spec["versions"]:
            by_id = {t.task_id: t for t in by_version[v]}
            tasks = [by_id[i] for i in pilot.sample_ids(by_version[v], n)]
            recs = [recorder.completion_for(t, records, spec["prompt_version"])
                    for t in tasks]
            name = f"{spec['model']}|{spec['prompt_version']}|v{v}"
            out["cells"][name] = cell(tasks, recs)
            ps[name] = out["cells"][name]["shuffled"][
                "severity_weighted_recall"]["p_one_sided"]
    ref = zs_runs.get(pilot.REFERENCE["model"])
    if ref and n_ref:
        v = pilot.REFERENCE["version"]
        by_id = {t.task_id: t for t in by_version[v]}
        tasks = [by_id[i] for i in pilot.sample_ids(by_version[v], n_ref)]
        recs = [recorder.completion_for(t, ref) for t in tasks]
        out["reference_cell"] = {
            "name": f"{pilot.REFERENCE['model']}|text-v1|v{v}",
            "what": "the committed R12 answers on the same ids; no new call",
            **cell(tasks, recs)}
    p_holm = controls.holm(ps) if ps else {}
    out["holm_shuffled_recall"] = {"family_size": len(ps), "p": ps,
                                   "p_holm": p_holm}
    reading = {}
    for name, c in out["cells"].items():
        d = c["constant_modal"]["model_minus_constant"]["severity_weighted_recall"]
        f = c["comparators"][lmrow.FLOOR]["model_minus_floor"][
            "severity_weighted_recall"]
        reading[name] = {
            "depends_on_the_form": bool(p_holm[name] < 0.05 and d["diff"] > 0),
            "clears_the_cue_floor": bool(f["ci95"][0] > 0)}
    out["reading"] = reading
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report", "select-constants"])
    ap.add_argument("--data-dir", default=str(ROOT / "forge" / "data"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "LM_CONTROLS.json"))
    ap.add_argument("--train", default=None)
    ap.add_argument("--check", action="store_true")
    o = ap.parse_args()
    if o.cmd == "select-constants":
        path = Path(o.train or Path(o.data_dir) / "train.seed4242.pos304.jsonl")
        train = [Task.model_validate_json(ln)
                 for ln in path.read_text().splitlines() if ln.strip()]
        got = controls.best_constants(train)
        print(json.dumps({str(k): v for k, v in got.items()}, indent=2))
        same = all(tuple(got[k]["types"]) == controls.TRAIN_CONSTANTS[k]
                   for k in controls.TRAIN_CONSTANTS)
        print("OK: matches controls.TRAIN_CONSTANTS" if same
              else "DIFFERS from controls.TRAIN_CONSTANTS")
        return 0 if same else 1
    a, b = gap.benchmark_pair(o.data_dir, expect=gap.committed_digests())
    by_version = {"0.3": b, "0.4": v04_tasks(Path(o.data_dir))}
    zs = {p.name[len("completions."):-len(".jsonl")]: recorder.load_records(p)
          for p in sorted(ZS.glob("completions.*.jsonl"))}
    report = {
        "what": "Answer-independent controls for the zero-shot model rows "
                "(post hoc) and the prompt / model-family pilot, recomputed "
                "from the committed raw completions. Protocol: "
                "docs/DECISIONS.md R15, parts A and D. Regenerate with "
                "`make lm-controls`.",
        "controls": {
            "constant_modal": "the row's most frequent answer (sorted "
                              "taxonomy ids; the most frequent exact answer "
                              "with those ids, as the model wrote it), given "
                              "to every form; uses no gold",
            "constant_train_k": {
                "types": {str(k): list(v)
                          for k, v in controls.TRAIN_CONSTANTS.items()},
                "selected_on": "training split, seed 4242, position seed "
                               "304, 1000 forms; never the benchmark"},
            "shuffled": {"permutations": controls.PERMUTATIONS,
                         "seed": controls.PERMUTATION_SEED,
                         "p": "one-sided, (1 + #{permuted >= observed}) / "
                              "(1 + permutations)"},
            "bootstrap": {"unit": "task", "resamples": controls.RESAMPLES,
                          "seed": controls.BOOT_SEED}},
        "registered_rows": registered_rows(zs, a, b),
        "pilot": pilot_block(by_version, zs, PL),
    }
    text = json.dumps(report, indent=2) + "\n"
    out = Path(o.out)
    if o.check:
        if not out.exists() or out.read_text() != text:
            print(f"STALE: {out} differs from a fresh run", file=sys.stderr)
            return 1
        print(f"OK: {out} matches a fresh run")
        return 0
    out.write_text(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
