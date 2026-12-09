"""Merge the output files of several `lm_generate.py` processes into one
completions file, in the order of the prompt file (docs/DECISIONS.md R12,
deviation P1).

Imports nothing from the benchmark. Refuses a record whose prompt is not in
the prompt file, two records for one prompt, and records that disagree on
the model file or the decoding settings. A different `threads` value is
refused too: the answer of a greedy llama.cpp run is not independent of the
thread count (R14).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SAME = ("model_id", "model_file_sha256", "model_file_bytes", "decoding",
        "runtime", "threads", "prompt_version")


def merge(prompts: list[dict], shards: list[list[dict]]) -> list[dict]:
    order = [p["prompt_sha256"] for p in prompts]
    known, by = set(order), {}
    for recs in shards:
        for r in recs:
            h = r["prompt_sha256"]
            if h not in known:
                raise ValueError(f"record for a prompt not in the prompt file: {h}")
            if h in by:
                raise ValueError(f"two records for one prompt: {h}")
            by[h] = r
    if by:
        first = next(iter(by.values()))
        for r in by.values():
            for k in SAME:
                if r.get(k) != first.get(k):
                    raise ValueError(f"records disagree on {k!r}: "
                                     f"{r.get(k)!r} vs {first.get(k)!r}")
    return [by[h] for h in order if h in by]


def _read(p: str) -> list[dict]:
    return [json.loads(ln) for ln in Path(p).read_text().splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("shards", nargs="+")
    o = ap.parse_args()
    try:
        rows = merge(_read(o.prompts), [_read(s) for s in o.shards])
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    Path(o.out).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(f"wrote {o.out}: {len(rows)} records from {len(o.shards)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
