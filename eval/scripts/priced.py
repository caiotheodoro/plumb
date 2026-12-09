#!/usr/bin/env python3
"""Generate/check docs/PRICED.json. No model, no network."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from plumb_eval.priced import build_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="report", choices=["report"])
    ap.add_argument("--data-dir", default=str(ROOT / "forge" / "data"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "PRICED.json"))
    ap.add_argument("--check", action="store_true")
    o = ap.parse_args()
    text = json.dumps(build_report(o.data_dir), indent=2, sort_keys=True) + "\n"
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
