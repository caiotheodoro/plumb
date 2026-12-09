#!/usr/bin/env python3
"""Fixture-level H2H CLI skeleton. Real pilot/freeze/report modes refuse."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "forge" / "src"))

from plumb_eval.h2h import blocked_reason, validate_compact_rows, validate_freeze_payload  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pilot = sub.add_parser("pilot")
    pilot.add_argument("--rows")
    pilot.add_argument("--out")
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--payload")
    freeze.add_argument("--out")
    report = sub.add_parser("report")
    report.add_argument("--data-dir")
    report.add_argument("--check", action="store_true")
    validate = sub.add_parser("validate-fixtures")
    validate.add_argument("--rows", required=True)
    o = ap.parse_args()

    if o.cmd == "validate-fixtures":
        rows = [json.loads(line) for line in Path(o.rows).read_text().splitlines() if line.strip()]
        errors = validate_compact_rows(rows)
        if errors:
            print("; ".join(errors), file=sys.stderr)
            return 1
        print(f"OK: {len(rows)} compact fixture rows valid")
        return 0
    if o.cmd == "freeze" and o.payload:
        payload = json.loads(Path(o.payload).read_text())
        errors = validate_freeze_payload(payload)
        if errors:
            print("REFUSED: invalid H2H freeze payload: " + "; ".join(errors), file=sys.stderr)
            return 2
    print("REFUSED: " + blocked_reason(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
