#!/usr/bin/env python3
"""Regenerate docs/FLOORS.json (model-free floors for the seed-777 benchmark).

  cd eval && uv run python scripts/floors.py            # write
  cd eval && uv run python scripts/floors.py --check    # fail if stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from plumb_eval.floors import build_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "docs" / "FLOORS.json"))
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if --out differs from a fresh run")
    opts = ap.parse_args()
    text = json.dumps(build_report(opts.seed, opts.n), indent=2) + "\n"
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
