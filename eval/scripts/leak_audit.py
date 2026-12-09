#!/usr/bin/env python3
"""Multi-seed held-out leak audit -> docs/LEAK_SEEDS.json (DECISIONS R15 B).

  cd eval && uv run python scripts/leak_audit.py generate [--only I ...]
      generate the audit seeds (v0.4 and v0.5, 1000 forms each) and write
      docs/artifacts/leak_seeds/features.v<V>.seed<S>.json. Resumable: a
      table that exists is kept. About 110 CPU-seconds per table.
  cd eval && uv run python scripts/leak_audit.py report [--check]
      rebuild the report from the committed tables. --check also
      regenerates the first 20 forms of every table and compares.
  cd eval && uv run python scripts/leak_audit.py verify-tables
      regenerate every table in full and compare (the slow check).

No model, no network.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from plumb_forge.verify import verify_task  # noqa: E402

from plumb_eval import cuetwin, leak  # noqa: E402

ART = ROOT / "docs" / "artifacts" / "leak_seeds"


def table_path(d: Path, version: str, seed: int) -> Path:
    return d / f"features.v{version}.seed{seed}.json"


def make_table(version: str, seeds, n: int) -> dict:
    tasks = cuetwin.generate(seeds[0], n, seeds[1], seeds[2],
                             cue_version=version)
    if any(t.expected != verify_task(t) for t in tasks):
        raise ValueError("stored gold differs from the oracle")
    return leak.features(tasks, seeds)


def load(d: Path) -> dict:
    return {v: [json.loads(table_path(d, v, s[0]).read_text())
                for s in leak.SEEDS] for v in leak.VERSIONS}


def prefix_matches(ft: dict, version: str, seeds) -> bool:
    fresh = make_table(version, seeds, leak.PREFIX)
    k = leak.PREFIX
    return (fresh["signature_digest_sha256"]
            == ft["prefix"]["signature_digest_sha256"]
            and all(fresh[g][name] == ft[g][name][:k]
                    for g in ("fields", "labels", "presence")
                    for name in fresh[g]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "report", "verify-tables"])
    ap.add_argument("--tables-dir", default=str(ART))
    ap.add_argument("--out", default=str(ROOT / "docs" / "LEAK_SEEDS.json"))
    ap.add_argument("--only", type=int, nargs="*", default=None,
                    help="seed indices 0..9 (generate)")
    ap.add_argument("--check", action="store_true")
    o = ap.parse_args()
    d = Path(o.tables_dir)
    if o.cmd == "generate":
        d.mkdir(parents=True, exist_ok=True)
        for i, seeds in enumerate(leak.SEEDS):
            if o.only is not None and i not in o.only:
                continue
            for v in leak.VERSIONS:
                p = table_path(d, v, seeds[0])
                if p.exists():
                    continue
                c0, t0 = time.process_time(), time.time()
                ft = make_table(v, seeds, leak.N)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(ft, separators=(",", ":")) + "\n")
                tmp.rename(p)
                print(f"wrote {p.name} cpu_s={time.process_time() - c0:.1f} "
                      f"wall_s={time.time() - t0:.1f}", flush=True)
        return 0
    tables = load(d)
    if o.cmd == "verify-tables":
        bad = 0
        for v in leak.VERSIONS:
            for ft, seeds in zip(tables[v], leak.SEEDS, strict=False):
                same = make_table(v, seeds, leak.N) == ft
                bad += not same
                print(f"v{v} seed {seeds[0]}: {'OK' if same else 'DIFFERS'}",
                      flush=True)
        return 1 if bad else 0
    text = json.dumps(leak.build_report(tables), indent=2) + "\n"
    out = Path(o.out)
    if o.check:
        if not out.exists() or out.read_text() != text:
            print(f"STALE: {out} differs from a fresh run", file=sys.stderr)
            return 1
        for v in leak.VERSIONS:
            for ft, seeds in zip(tables[v], leak.SEEDS, strict=False):
                if not prefix_matches(ft, v, seeds):
                    print(f"STALE: v{v} seed {seeds[0]}: the first "
                          f"{leak.PREFIX} regenerated forms differ from the "
                          "committed table", file=sys.stderr)
                    return 1
        print(f"OK: {out} matches a fresh run; the first {leak.PREFIX} forms "
              "of every table regenerate identically")
        return 0
    out.write_text(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
