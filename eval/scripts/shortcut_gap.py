#!/usr/bin/env python3
"""Regenerate docs/SHORTCUT_GAP.json (v0.2 minus v0.3, model-free predictors).

  cd eval && uv run python scripts/shortcut_gap.py            # write
  cd eval && uv run python scripts/shortcut_gap.py --check    # fail if stale

`--data-dir` reuses cached task files (verified against the committed
docs/FLOORS.json digests and the oracle); without it both files are generated.
Exits 2 when the instrument controls fail, whatever else was asked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from plumb_eval import gap  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "SHORTCUT_GAP.json"))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if --out differs from a fresh run")
    opts = ap.parse_args()
    a, b = gap.benchmark_pair(opts.data_dir, expect=gap.committed_digests())
    # As with FLOORS.json, reproduce the frozen historical artifact under
    # the explicit legacy precision flag; new analyses use null semantics.
    rep = gap.build_report(a, b, legacy_vacuous_precision=True)
    text = json.dumps(rep, indent=2) + "\n"
    out = Path(opts.out)
    if not rep["controls"]["instrument_valid"]:
        print("INSTRUMENT INVALID: a control failed; v0.3 must not be used "
              f"as a position twin. {rep['controls']}", file=sys.stderr)
        if not opts.check:
            out.write_text(text)
        return 2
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
