#!/usr/bin/env python3
"""Rebuild every Path A full-size number from the committed per-task rows.

No network, no model, no GPU. Reads docs/artifacts/path_a/eval-*.rows.json
(copied from the public Hub eval artifacts; hashes in MANIFEST.json) and
writes docs/PATH_A_PAIRED.json:

  - point estimates and the published per-arm bootstrap intervals;
  - verdict accuracy, flag rate, and false-flag rate on PASS tasks, beside
    the always-FLAG floor;
  - paired task-level bootstrap differences between arms, and of each arm
    against always-FLAG on verdict accuracy, with Holm adjustment.

  cd curriculum && uv run python scripts/reproduce_path_a.py [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "curriculum" / "src"))

from plumb_forge.score import summarize  # noqa: E402

from plumb_curriculum.intervals import (  # noqa: E402
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    PAIRED_KEYS,
    bootstrap_metrics,
    holm,
    paired_bootstrap,
)

ART = ROOT / "docs" / "artifacts" / "path_a"
ARMS = ("handseeded", "ornith", "blended")
COMPARISONS = (("blended", "handseeded"), ("handseeded", "ornith"),
               ("blended", "ornith"))
TRAIN_TASKS = {"handseeded": 223, "ornith": 58, "blended": 281}


def load_rows(art: Path = ART) -> dict[str, dict]:
    manifest = json.loads((art / "MANIFEST.json").read_text())
    out = {}
    for arm in ARMS:
        name = f"eval-{arm}.rows.json"
        raw = (art / name).read_bytes()
        want = manifest["files"][name]["rows_sha256"]
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} != manifest {want}")
        out[arm] = json.loads(raw)
    ids = out[ARMS[0]]["task_ids"]
    for arm in ARMS:
        if out[arm]["task_ids"] != ids:
            raise SystemExit(f"{arm}: task order differs; pairing is invalid")
    return out


def always_flag_rows(rows: list[dict]) -> list[dict]:
    """Score rows of a predictor that emits something on every task. Only the
    fields `verdict_accuracy` reads are meaningful."""
    return [dict(r, parsed=1.0, emitted=1.0) for r in rows]


def arm_summary(rows: list[dict], resamples: int, seed: int,
                legacy_vacuous_precision: bool = False) -> dict:
    s = summarize(rows, legacy_vacuous_precision)
    pass_rows = [r for r in rows if r["total"] == 0]
    b = bootstrap_metrics(rows, resamples=resamples, seed=seed,
                          legacy_vacuous_precision=legacy_vacuous_precision)
    return {
        "n": len(rows),
        "point": {k: s[k] for k in (
            "parse_rate", "severity_weighted_recall", "high_recall",
            "precision", "corrected_figure_exact_match",
            "false_positives_per_task", "verdict_accuracy", "flag_rate")},
        "false_flag_rate_on_pass_tasks":
            sum(1 for r in pass_rows if r["parsed"] and r["emitted"] > 0)
            / len(pass_rows) if pass_rows else None,
        "ci95_unpaired": {k: b[k]["ci95"] for k in (
            "severity_weighted_recall", "high_recall", "precision",
            "corrected_figure_exact_match")},
    }


def build(resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED,
          art: Path = ART, legacy_vacuous_precision: bool = False) -> dict:
    data = load_rows(art)
    rows = {a: data[a]["rows"] for a in ARMS}
    n = len(rows[ARMS[0]])
    flag_fraction = sum(1 for r in rows[ARMS[0]] if r["total"] > 0) / n
    out: dict = {
        "what": "Path A full-size arms recomputed from committed per-task "
                "rows. Regenerate with `make path-a`.",
        "source": "docs/artifacts/path_a/MANIFEST.json",
        "n": n, "resamples": resamples, "seed": seed,
        "caveats": [
            "One training run per arm (seed 7). Intervals cover benchmark-"
            "task sampling only, not training-seed variance.",
            "Arms differ in training-set size (223 / 58 / 281) and PASS "
            "fraction; differences are not attributable to curriculum alone.",
            "corrected_figure_exact_match here is scored against benchmark "
            "v0.1 gold strings (`:g`); the predictions' text was not kept, so "
            "it cannot be re-scored under v0.2 and is not comparable with it.",
            "verdict_accuracy: predicted FLAG iff >=1 exception emitted; "
            "unparseable = wrong.",
        ],
        "always_flag_floor": {"verdict_accuracy": flag_fraction},
        "train_tasks": TRAIN_TASKS,
        "arms": {a: arm_summary(rows[a], resamples, seed,
                                legacy_vacuous_precision) for a in ARMS},
        "paired": {},
        "vs_always_flag_verdict_accuracy": {},
    }
    family: dict[str, float] = {}
    for a, b in COMPARISONS:
        key = f"{a}_minus_{b}"
        res = paired_bootstrap(rows[a], rows[b], resamples, seed,
                               legacy_vacuous_precision=legacy_vacuous_precision)
        out["paired"][key] = res
        for k in PAIRED_KEYS:
            if res[k]["p_two_sided"] is not None:
                family[f"{key}:{k}"] = res[k]["p_two_sided"]
    floor = always_flag_rows(rows[ARMS[0]])
    for a in ARMS:
        res = paired_bootstrap(rows[a], floor, resamples, seed,
                               keys=("verdict_accuracy",),
                               legacy_vacuous_precision=legacy_vacuous_precision)
        out["vs_always_flag_verdict_accuracy"][a] = res["verdict_accuracy"]
        family[f"{a}_minus_always_flag:verdict_accuracy"] = \
            res["verdict_accuracy"]["p_two_sided"]
    adj = holm(family)
    out["holm"] = {
        "family_size": len(family),
        "note": "Holm-adjusted two-sided bootstrap p over every comparison "
                "in this file. p is floored at 1/resamples, so the smallest "
                "adjusted value is family_size/resamples.",
        "adjusted_p": {k: adj[k] for k in sorted(adj)},
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default=str(ROOT / "docs" / "PATH_A_PAIRED.json"))
    ap.add_argument("--check", action="store_true")
    opts = ap.parse_args()
    # The committed report is frozen scorer-2 evidence; reproduce it
    # byte-exactly under the explicit compatibility flag.
    text = json.dumps(build(opts.resamples, opts.seed,
                            legacy_vacuous_precision=True),
                      indent=2) + "\n"
    out = Path(opts.out)
    if opts.check:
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
