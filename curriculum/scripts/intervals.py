#!/usr/bin/env python3
"""Bootstrap CIs from an mlx_eval_text artifact (results_accum).

  uv run python scripts/intervals.py --eval data/eval/eval-handseeded.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from plumb_curriculum.intervals import intervals_from_eval_artifact


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="eval-{run}.json artifact")
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=None)
    opts = ap.parse_args()
    out = intervals_from_eval_artifact(opts.eval, resamples=opts.resamples, seed=opts.seed)
    text = json.dumps(out, indent=2)
    print(text)
    if opts.out:
        Path(opts.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
