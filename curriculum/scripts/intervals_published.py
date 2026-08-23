#!/usr/bin/env python3
"""Bootstrap CIs for already-published Path-A eval artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from plumb_curriculum.intervals import intervals_from_eval_artifact

RUNS = ("base", "handseeded", "ornith", "blended",
        "equal-handseeded", "equal-ornith", "equal-blended",
        "strat-handseeded", "strat-blended",
        "pow-ornith", "pow-handseeded")


def main() -> None:
    out_dir = Path("data/eval")
    all_out = {}
    for run in RUNS:
        p = out_dir / f"eval-{run}.json"
        if not p.exists():
            print(f"skip {run} (missing)")
            continue
        art = json.loads(p.read_text())
        if not art.get("results_accum"):
            print(f"skip {run} (no results_accum)")
            continue
        iv = intervals_from_eval_artifact(p, resamples=10_000, seed=11)
        (out_dir / f"intervals-{run}.json").write_text(json.dumps(iv, indent=2) + "\n")
        sw = iv["severity_weighted_recall"]
        print(f"{run:22s} sw={sw['point']:.3f} [{sw['ci95'][0]:.3f},{sw['ci95'][1]:.3f}]")
        all_out[run] = iv
    Path("data/eval/intervals-published.json").write_text(json.dumps(all_out, indent=2) + "\n")


if __name__ == "__main__":
    main()
