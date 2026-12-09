#!/usr/bin/env python3
"""Assemble equal-N curricula from grown buffers + hand-seeded train.

Subsample to equal N, 50/50 blend, contamination-audit vs seed-777,
write Task JSONL + text datasets.

  PYTHONPATH=src:../forge/src:../model/src uv run python scripts/assemble_equal_n.py
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from plumb_forge.schema import Task

from plumb_curriculum.buffer import BufferEntry, TaskBuffer, content_dump, jaccard, shingles
from plumb_curriculum.textdata import build_dataset


def load_buffer_tasks(path: Path) -> list[Task]:
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.append(BufferEntry.model_validate_json(line).task)
    return out


def load_tasks(path: Path) -> list[Task]:
    return [Task.model_validate_json(ln) for ln in path.read_text().splitlines() if ln.strip()]


def filter_novelty_floor(entries: list[BufferEntry], floor: float) -> list[BufferEntry]:
    buf = TaskBuffer()
    kept = []
    for e in entries:
        if buf.novelty(e.proposal, e.task) >= floor:
            buf.add(e)
            kept.append(e)
    return kept


def profile(tasks: list[Task]) -> str:
    d = [t.difficulty for t in tasks]
    cnt = Counter(len(t.expected.exceptions) for t in tasks)
    n = len(tasks) or 1
    return (f"n={len(tasks)} mean_d={sum(d)/n:.2f} "
            f"easy={sum(1 for x in d if x<0.4)/n:.0%} "
            f"PASS={cnt.get(0,0)/n:.0%} single={cnt.get(1,0)/n:.0%} "
            f"double={cnt.get(2,0)/n:.0%}")


def audit(tasks: list[Task], bench: list[Task]) -> dict:
    bench_sigs = {t.signature for t in bench}
    bench_sh = [shingles(content_dump(t)) for t in bench]
    leaked = [t.signature for t in tasks if t.signature in bench_sigs]
    near = []
    for t in tasks:
        s = shingles(content_dump(t))
        sim = max((jaccard(s, b) for b in bench_sh), default=0.0) if s else 0.0
        if sim >= 0.5:
            near.append((t.signature, round(sim, 3)))
    return {"exact": len(leaked), "near": len(near), "near_examples": near[:8]}


def write_tasks(path: Path, tasks: list[Task]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(t.model_dump_json() for t in tasks) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="0 = min of all sources")
    ap.add_argument("--novelty-floor", type=float, default=0.3)
    ap.add_argument("--min-n", type=int, default=16,
                    help="refuse assemble if equal N is below this (underpowered)")
    ap.add_argument("--drop-below", type=int, default=0,
                    help="drop sources smaller than this before taking min N")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train", default="../forge/data/train.jsonl")
    ap.add_argument("--benchmark", default="../forge/data/benchmark.jsonl")
    opts = ap.parse_args()
    root = Path("data")
    bench = load_tasks(Path(opts.benchmark))
    hand = load_tasks(Path(opts.train))

    sources: dict[str, list[Task]] = {"handseeded": hand}
    for name, buf in (
        ("naive", root / "buffer-naive.jsonl"),
        ("mix", root / "buffer-mix.jsonl"),
        ("error", root / "buffer-error.jsonl"),
        ("mockanchored", root / "buffer-mock-clean.jsonl"),
    ):
        if buf.exists():
            sources[name] = load_buffer_tasks(buf)

    if opts.drop_below:
        dropped = {k: len(v) for k, v in sources.items() if len(v) < opts.drop_below}
        sources = {k: v for k, v in sources.items() if len(v) >= opts.drop_below}
        if dropped:
            print(f"dropped undersized sources {dropped}")
        if len(sources) < 2:
            raise SystemExit(f"not enough sources after drop-below={opts.drop_below}")

    sizes = {k: len(v) for k, v in sources.items()}
    n = opts.n or min(sizes.values())
    print(f"sources {sizes} -> equal N={n}")
    if n < opts.min_n:
        raise SystemExit(
            f"REFUSE: equal N={n} < min-n={opts.min_n}; sizes={sizes}. "
            "Grow mix/error buffers before training (N=1-2 is not a study).")

    rng = random.Random(opts.seed)
    equal: dict[str, list[Task]] = {}
    for name, tasks in sources.items():
        ordered = sorted(tasks, key=lambda t: t.signature)
        rng.shuffle(ordered)
        equal[name] = ordered[:n]
        print(f"  {name:14s} {profile(equal[name])}")

    if "naive" in equal and "handseeded" in equal:
        half = n // 2
        blend = equal["naive"][:half] + equal["handseeded"][: n - half]
        rng.shuffle(blend)
        equal["blend"] = blend
        print(f"  {'blend':14s} {profile(blend)}")

    audits = {}
    for name, tasks in equal.items():
        a = audit(tasks, bench)
        audits[name] = a
        print(f"  audit {name}: exact={a['exact']} near={a['near']}")
        if a["exact"]:
            raise SystemExit(f"EXACT LEAK in {name}")
        tmp = Path(f"/tmp/eq-{name}.jsonl")
        write_tasks(tmp, tasks)
        st = build_dataset(tmp, root / f"text-eq-{name}", seed=opts.seed)
        print(f"  dataset {name} -> {st}")

    out = {
        "n": n, "sizes": sizes, "audits": audits,
        "profiles": {k: profile(v) for k, v in equal.items()},
    }
    (root / "equal-n-clean.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"n": n, "sizes": sizes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
