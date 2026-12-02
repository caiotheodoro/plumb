#!/usr/bin/env python3
"""Zero-shot language-model rows (docs/DECISIONS.md R10/R11).

  cd eval && uv run python scripts/lm_zero_shot.py prepare --out-dir DIR
      write DIR/prompts.<model>.jsonl (no gold) for eval/scripts/lm_generate.py
  cd eval && uv run python scripts/lm_zero_shot.py aggregate [--check]
      re-parse and re-score the committed raw completions ->
      docs/LM_ZERO_SHOT.json. No model, no network.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from plumb_eval import gap, lmrow, recorder  # noqa: E402

ART = ROOT / "docs" / "artifacts" / "lm_zero_shot"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "aggregate"])
    ap.add_argument("--data-dir", default=str(ROOT / "forge" / "data"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--records-dir", default=str(ART))
    ap.add_argument("--out", default=str(ROOT / "docs" / "LM_ZERO_SHOT.json"))
    ap.add_argument("--check", action="store_true")
    o = ap.parse_args()
    a, b = gap.benchmark_pair(o.data_dir, expect=gap.committed_digests())
    if o.cmd == "prepare":
        if not o.out_dir:
            ap.error("prepare needs --out-dir")
        ba, bb = {t.task_id: t for t in a}, {t.task_id: t for t in b}
        order = recorder.subset_order([t.task_id for t in a], lmrow.SALT)
        Path(o.out_dir).mkdir(parents=True, exist_ok=True)
        for name, n in lmrow.PLANNED.items():
            rows = recorder.prompt_rows([(ba[i], bb[i]) for i in order[:n]])
            p = Path(o.out_dir) / f"prompts.{name}.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"wrote {p}: {len(rows)} prompts for {n} task pairs")
        return 0
    runs = {}
    for p in sorted(Path(o.records_dir).glob("completions.*.jsonl")):
        name = p.name[len("completions."):-len(".jsonl")]
        runs[name] = recorder.load_records(p)
    if not runs:
        print(f"no completions.*.jsonl under {o.records_dir}", file=sys.stderr)
        return 1
    text = json.dumps(lmrow.build_report(runs, a, b), indent=2) + "\n"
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
