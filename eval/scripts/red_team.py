#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLAIMS = ROOT / "docs" / "CLAIMS.json"
OUT = ROOT / "docs" / "RED-TEAM.md"


def render() -> str:
    claims = json.loads(CLAIMS.read_text())["claims"]
    lines = [
        "# Red team",
        "",
        "Each entry attacks one headline claim. The machine-readable ledger is `docs/CLAIMS.json`; this prose is generated from it and the hand-written attack text stored there.",
        "",
    ]
    for c in claims:
        date = c.get("date")
        if not date:
            raise ValueError(f"claim {c['id']} lacks a ledger review date")
        lines += [f"## {c['id']} — {c['status']}", "", f"**Attack.** {c['attack']}", "", f"**Date.** {date}.", ""]
        if c.get("artifact"):
            evidence = f"`{c['artifact']}`"
            if c.get("field"):
                evidence += f" `{c['field']}`"
            lines += [f"**Evidence.** {evidence}.", ""]
        else:
            lines += ["**Evidence.** No committed artifact.", ""]
        lines += [f"**Resolution.** {c['resolution']}", "", f"**Disposition.** {c['status']}.", ""]
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    o = ap.parse_args()
    text = render()
    if o.check:
        if not OUT.exists() or OUT.read_text() != text:
            print("STALE: docs/RED-TEAM.md", file=sys.stderr)
            return 1
        print("OK: docs/RED-TEAM.md")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
