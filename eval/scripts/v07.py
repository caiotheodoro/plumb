#!/usr/bin/env python3
"""PLUMB-V07-CONFIRM preparation CLI.

This skeleton validates payloads and exposes the frozen interfaces.  It does
not create a real freeze artifact, derive production seeds, generate data, or
report measurements in this wave: those steps require the #6 generator spec,
an owner resource cap, pilot readings, an authorized AWS run, and a pushed
freeze tag.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "forge" / "src"))

from plumb_eval.v07 import seeds, validate_freeze_payload  # noqa: E402


def _write_or_check(text: str, out: Path, check: bool) -> int:
    if check:
        if not out.exists() or out.read_text() != text:
            print(f"STALE: {out} differs", file=sys.stderr)
            return 1
        print(f"OK: {out} matches")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    freeze = sub.add_parser("freeze", help="validate/write a freeze payload skeleton")
    freeze.add_argument("--payload", help="JSON payload proposed by the owner/protocol author")
    freeze.add_argument("--out", default=str(ROOT / "artifacts" / "v07" / "freeze.json"))
    freeze.add_argument("--check", action="store_true")

    sd = sub.add_parser("seeds", help="derive seeds from an already pushed freeze tag")
    sd.add_argument("--tag", default="v07-freeze")
    sd.add_argument("--out")
    sd.add_argument("--check", action="store_true")

    data = sub.add_parser("data", help="refuse: generation is post-freeze measurement setup")
    data.add_argument("--seeds")
    data.add_argument("--data-dir")

    rep = sub.add_parser("report", help="refuse unless committed rows and a freeze exist")
    rep.add_argument("--data-dir")
    rep.add_argument("--check", action="store_true")

    o = ap.parse_args()
    if o.cmd == "freeze":
        if not o.payload:
            print(
                "REFUSED: no pilot readings, owner instance-hours cap, generator v0.7 "
                "specification, Ornith revision/sha256, or authorized freeze tag exist in this wave",
                file=sys.stderr,
            )
            return 2
        payload = json.loads(Path(o.payload).read_text())
        errors = validate_freeze_payload(payload)
        if errors:
            print("REFUSED: invalid freeze payload: " + "; ".join(errors), file=sys.stderr)
            return 2
        return _write_or_check(json.dumps(payload, indent=2, sort_keys=True) + "\n", Path(o.out), o.check)
    if o.cmd == "seeds":
        try:
            got = seeds(o.tag)
        except Exception as exc:  # subprocess/CalledProcessError text is environment-specific
            print(f"REFUSED: cannot resolve freeze tag {o.tag!r}: {exc}", file=sys.stderr)
            return 2
        text = json.dumps(got, indent=2, sort_keys=True) + "\n"
        if o.out:
            return _write_or_check(text, Path(o.out), o.check)
        print(text, end="")
        return 0
    if o.cmd == "data":
        print("REFUSED: v0.7 data generation is post-freeze work and generator v0.7 is absent", file=sys.stderr)
        return 2
    if o.cmd == "report":
        print("REFUSED: no registered v0.7 rows or frozen result artifact exist", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
