#!/usr/bin/env python3
"""Measure the contamination monitor: false alarms on clean train sets and
detection of planted leaks. Writes docs/CONTAMINATION_AUDIT.json.

The published train sets are not in the tree (`*.jsonl` is ignored). Fetch:

  B=https://huggingface.co/datasets/caiotheodoro/plumb/resolve/main/data
  for f in train_handseeded train_ornith train_blended; do
    curl -sL -o /tmp/$f.jsonl $B/$f.jsonl; done

  cd forge && uv run python scripts/contamination_audit.py \
      --train handseeded=/tmp/train_handseeded.jsonl \
      --train ornith=/tmp/train_ornith.jsonl \
      --train blended=/tmp/train_blended.jsonl

The benchmark side is regenerated in memory from seed 777, never downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))

from plumb_forge import contamination as C  # noqa: E402
from plumb_forge.generate import task  # noqa: E402
from plumb_forge.schema import Task  # noqa: E402

N_PLANT = 50
DELTAS = (0.01, 1.0, 50.0)


def _load(path: str) -> list[Task]:
    return [Task.model_validate_json(l) for l in open(path) if l.strip()]


def _gen(seed: int, n: int) -> list[Task]:
    rng = random.Random(seed)
    return [task(rng, seed, n_exceptions=rng.choice([0, 1, 1, 2]),
                 difficulty=round(rng.random(), 2)) for _ in range(n)]


def _resign(t: Task) -> Task:
    t.signature = C.signature_of(t)
    return t


def one_field(t: Task, delta: float, rng: random.Random) -> Task:
    t = t.model_copy(deep=True)
    f = rng.choice(["completed_stored", "less_retainage", "prior_payments",
                    "current_due"])
    setattr(t.payapp, f, round(getattr(t.payapp, f) + delta, 2))
    return _resign(t)


def all_fields(t: Task, delta: float, rng: random.Random) -> Task:
    t = t.model_copy(deep=True)
    p, c = t.payapp, t.context
    for f in ("completed_stored", "less_retainage", "prior_payments",
              "current_due"):
        setattr(p, f, round(getattr(p, f) + rng.uniform(-delta, delta), 2))
    for l in p.lines:
        for f in ("contract_amount", "this_period", "cumulative", "balance"):
            setattr(l, f, round(getattr(l, f) + rng.uniform(-delta, delta), 2))
    c.contract_sum = round(c.contract_sum + rng.uniform(-delta, delta), 2)
    return _resign(t)


def renamed(t: Task, delta: float, rng: random.Random) -> Task:
    """Descriptions renamed, state and difficulty changed, one field moved:
    defeats the structural key; only the money-vector rule can catch it."""
    t = one_field(t, delta, rng)
    names = {}
    for l in t.payapp.lines:
        names.setdefault(l.description, f"Item {len(names) + 1}")
        l.description = names[l.description]
    t.context.prior_cumulative = {names.get(k, k): v for k, v in
                                  t.context.prior_cumulative.items()}
    t.context.state = "ZZ"
    t.difficulty = round(1.0 - t.difficulty, 2)
    return _resign(t)


def composite(t: Task, delta: float, rng: random.Random) -> Task:
    """Renamed/restated plus reordered lines and change orders: the round-80
    composite evasion. Rename defeats the structural key; reordering defeated
    the positional money comparison before the canonical order-invariant
    money vector (DECISIONS.md R34)."""
    t = renamed(t, delta, rng)
    rng.shuffle(t.payapp.lines)
    rng.shuffle(t.context.change_orders)
    return _resign(t)


def rounded_bucket_key(t: Task) -> tuple:
    """Rejected candidate (K3): amounts rounded to $100 buckets."""
    return (tuple(sorted(e.type.value for e in t.expected.exceptions)),
            tuple(round(x / 100) for x in C.money_vector(t)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="append", default=[],
                    metavar="NAME=PATH")
    ap.add_argument("--out", default=str(ROOT / "docs" / "CONTAMINATION_AUDIT.json"))
    opts = ap.parse_args()
    bench = _gen(777, 1000)
    head = bench[:N_PLANT]
    out: dict = {
        "what": "False alarms and planted-leak detection for "
                "plumb_forge.contamination. Regenerate with "
                "forge/scripts/contamination_audit.py.",
        "benchmark": {"seed": 777, "n": len(bench)},
        "tol_dollars": C.DEFAULT_TOL,
        "clean": {}, "planted": {}, "rejected_rounded_bucket_key": {},
    }
    trains = {"fresh_seed7_n2000": (_gen(7, 2000), None)}
    for spec in opts.train:
        name, path = spec.split("=", 1)
        trains[name] = (_load(path),
                        hashlib.sha256(Path(path).read_bytes()).hexdigest())
    for name, (tr, sha) in trains.items():
        r = C.report(tr, bench)
        out["clean"][name] = {
            "n_train": r["n_train"], "sha256": sha,
            "exact_overlap": r["exact_overlap"],
            "near_duplicates": r["near_duplicates"],
            "template_overlap": round(r["template_overlap"], 4),
        }
    for mode, fn in (("one_field", one_field), ("all_fields_jitter", all_fields),
                     ("renamed_restated_one_field", renamed),
                     ("composite_reorder_rename", composite)):
        for d in DELTAS:
            rng = random.Random(1)
            planted = [fn(t, d, rng) for t in head]
            r = C.report(planted, head)
            idx = {rounded_bucket_key(t) for t in planted}
            key = f"{mode}@{d:g}"
            out["planted"][key] = {
                "n": N_PLANT, "exact_overlap": r["exact_overlap"],
                "near_duplicates_caught": r["near_duplicates"]}
            out["rejected_rounded_bucket_key"][key] = sum(
                1 for t in head if rounded_bucket_key(t) in idx)
    stale = [C.plant_stale_signature_copy(t) for t in head]
    old_index = {t.signature: t.task_id for t in stale}  # pre-fix behaviour
    out["planted"]["verbatim_stale_signature"] = {
        "n": N_PLANT,
        "caught_by_stored_field_lookup_old": sum(
            1 for t in head if t.signature in old_index),
        "exact_overlap_caught": C.report(stale, head)["exact_overlap"]}
    Path(opts.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
