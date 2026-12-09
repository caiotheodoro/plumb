#!/usr/bin/env python3
"""Build a residual-error profile from a Path-A eval artifact + task counts.

The profile is empirical p_success by injection-count, for retargeting D.
Pass an eval of the object-level policy on TRAIN tasks (never seed-777).

  uv run python scripts/build_error_profile.py \
      --eval data/eval/eval-train-base.json --out data/error-profile.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def profile_from_eval(artifact: dict) -> dict:
    preds = artifact.get("per_prediction") or []
    rows = artifact.get("results_accum") or []
    if len(preds) != len(rows):
        raise SystemExit(f"per_prediction ({len(preds)}) != results_accum ({len(rows)})")
    stats: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for pred, row in zip(preds, rows, strict=False):
        k = int(pred.get("n_exp", 0))
        solved = row.get("caught", 0) == row.get("total", 0) and row.get("fp", 0) == 0
        stats[k][1] += 1
        stats[k][0] += int(bool(solved))
    by_count = {str(k): (ok / n if n else 0.5) for k, (ok, n) in sorted(stats.items())}
    n_all = sum(n for _, n in stats.values())
    ok_all = sum(ok for ok, _ in stats.values())
    return {
        "by_count": by_count,
        "default": (ok_all / n_all) if n_all else 0.5,
        "n": n_all,
        "source": artifact.get("run"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", default="data/error-profile.json")
    opts = ap.parse_args()
    art = json.loads(Path(opts.eval).read_text())
    prof = profile_from_eval(art)
    Path(opts.out).parent.mkdir(parents=True, exist_ok=True)
    Path(opts.out).write_text(json.dumps(prof, indent=2) + "\n")
    print(json.dumps(prof, indent=2))
    print(f"-> {opts.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
