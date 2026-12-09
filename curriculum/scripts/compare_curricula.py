#!/usr/bin/env python3
"""Path-A head-to-head: base vs hand-seeded vs Ornith vs blended.

Reads the eval-{run}.json artifacts produced by mlx_eval_text.py and prints the
curriculum comparison table (same model, same oracle, same seed-777 benchmark —
only the training curriculum varies).

  uv run --python .venv/bin/python python scripts/compare_curricula.py --eval-dir data/eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ("parse_rate", "severity_weighted_recall", "high_recall",
           "precision", "corrected_figure_exact_match")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="data/eval")
    ap.add_argument("--runs", nargs="*", default=["base", "handseeded", "ornith", "blended"])
    ap.add_argument("--json-out", default=None)
    opts = ap.parse_args()

    rows = []
    versions = {}
    for run in opts.runs:
        p = Path(opts.eval_dir) / f"eval-{run}.json"
        if not p.exists():
            print(f"[warn] missing {p}")
            continue
        art = json.loads(p.read_text())
        versions[run] = art.get("benchmark_version")
        m = art.get("metrics", {})
        rows.append({"run": run, "n": art.get("n"), **{k: m.get(k) for k in METRICS},
                     "wall_s": round(art.get("metrics", {}).get("generation_seconds", 0))})

    if len(set(versions.values())) > 1:
        # v0.1 (unstamped), v0.2 and the position twin v0.3 are scored
        # against different gold or different task content: no shared table.
        print("refusing to compare artifacts of different benchmark versions: "
              + ", ".join(f"{r}={'unstamped' if v is None else 'v' + str(v)}"
                          for r, v in versions.items()))
        return 2
    print(f"benchmark version: "
          f"{next(iter(versions.values()), None) or 'unstamped'}")
    print(f"{'run':12s} {'n':>5s} {'parse':>6s} {'sw-recall':>9s} {'high':>6s} "
          f"{'prec':>6s} {'exact':>6s}")
    for r in rows:
        def fmt(v):
            return f"{v:.3f}" if isinstance(v, float) else str(v if v is not None else "-")
        print(f"{r['run']:12s} {r['n']:>5d} {fmt(r['parse_rate']):>6s} "
              f"{fmt(r['severity_weighted_recall']):>9s} {fmt(r['high_recall']):>6s} "
              f"{fmt(r['precision']):>6s} {fmt(r['corrected_figure_exact_match']):>6s}")
    if not rows:
        print("no eval artifacts found")
        return 1
    if opts.json_out:
        Path(opts.json_out).write_text(json.dumps(rows, indent=2) + "\n")
        print(f"-> {opts.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
