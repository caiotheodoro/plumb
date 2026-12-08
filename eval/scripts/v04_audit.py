#!/usr/bin/env python3
"""Benchmark v0.4 audit -> docs/V04.json (docs/DECISIONS.md R13).

  cd eval && uv run python scripts/v04_audit.py [--check]

Generates v0.3 and v0.4 (or reads the cached files under forge/data, which
are verified, never trusted). No model, no network.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from plumb_forge.schema import Task  # noqa: E402
from plumb_forge.verify import verify_task  # noqa: E402
from plumb_forge.version import CUE_TWIN_VERSION, tasks_version  # noqa: E402

from plumb_eval import cuetwin, gap  # noqa: E402


def v04_tasks(data_dir: Path) -> list[Task]:
    path = data_dir / f"benchmark.v{CUE_TWIN_VERSION}.jsonl"
    if path.exists():
        tasks = [Task.model_validate_json(ln)
                 for ln in path.read_text().splitlines() if ln.strip()]
    else:
        tasks = cuetwin.generate()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    if tasks_version(tasks, str(path)) != CUE_TWIN_VERSION or len(tasks) != 1000:
        raise ValueError(f"{path}: not 1000 tasks of benchmark v{CUE_TWIN_VERSION}")
    if any(t.expected != verify_task(t) for t in tasks):
        raise ValueError(f"{path}: stored gold differs from the oracle")
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "forge" / "data"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "V04.json"))
    ap.add_argument("--check", action="store_true")
    o = ap.parse_args()
    _, v03 = gap.benchmark_pair(o.data_dir, expect=gap.committed_digests())
    v04 = v04_tasks(Path(o.data_dir))
    # The committed v0.4 audit is frozen scorer-2 evidence; reproduce it
    # byte-exactly under the explicit compatibility flag.
    text = json.dumps(cuetwin.build_report(
        v03, v04, legacy_vacuous_precision=True), indent=2) + "\n"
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
