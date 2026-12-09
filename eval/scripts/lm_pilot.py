#!/usr/bin/env python3
"""Prompt / model-family pilot (docs/DECISIONS.md R15).

  cd eval && uv run python scripts/lm_pilot.py prepare --out-dir DIR
      write DIR/prompts.<run>.jsonl (no gold) for eval/scripts/lm_generate.py

The pilot is scored by eval/scripts/lm_controls.py from the raw completions
under docs/artifacts/lm_pilot/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "eval" / "scripts"))

from v04_audit import v04_tasks  # noqa: E402

from plumb_eval import gap, pilot  # noqa: E402


def benchmarks(data_dir: str) -> dict:
    _, v03 = gap.benchmark_pair(data_dir, expect=gap.committed_digests())
    return {"0.3": v03, "0.4": v04_tasks(Path(data_dir))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare"])
    ap.add_argument("--data-dir", default=str(ROOT / "forge" / "data"))
    ap.add_argument("--out-dir", required=True)
    o = ap.parse_args()
    by_version = benchmarks(o.data_dir)
    Path(o.out_dir).mkdir(parents=True, exist_ok=True)
    for run in pilot.RUNS:
        rows = pilot.prompt_rows(run, by_version)
        p = Path(o.out_dir) / f"prompts.{run}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"wrote {p}: {len(rows)} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
