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
import subprocess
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
    return [Task.model_validate_json(ln) for ln in open(path) if ln.strip()]


def _gen(seed: int, n: int) -> list[Task]:
    """Structured regeneration of the audit tasks.

    Image rendering is deterministic, uses a separate content-seeded RNG, and
    consumes no generator-stream randomness, while the contamination monitor
    reads only structured pay-app/context fields. Omitting
    rendering therefore measures the same contamination draw at a small fraction
    of the cost. The provenance block records this omission explicitly.
    """
    rng = random.Random(seed)
    return [task(rng, seed, n_exceptions=rng.choice([0, 1, 1, 2]),
                 difficulty=round(rng.random(), 2), render_image=False)
            for _ in range(n)]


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
    for ln in p.lines:
        for f in ("contract_amount", "this_period", "cumulative", "balance"):
            setattr(ln, f, round(getattr(ln, f) + rng.uniform(-delta, delta), 2))
    c.contract_sum = round(c.contract_sum + rng.uniform(-delta, delta), 2)
    return _resign(t)


def renamed(t: Task, delta: float, rng: random.Random) -> Task:
    """Descriptions renamed, state and difficulty changed, one field moved:
    defeats the structural key; only the money-vector rule can catch it."""
    t = one_field(t, delta, rng)
    names = {}
    for ln in t.payapp.lines:
        names.setdefault(ln.description, f"Item {len(names) + 1}")
        ln.description = names[ln.description]
    t.context.prior_cumulative = {names.get(k, k): v for k, v in
                                  t.context.prior_cumulative.items()}
    t.context.state = "ZZ"
    t.difficulty = round(1.0 - t.difficulty, 2)
    return _resign(t)


def composite(t: Task, delta: float, rng: random.Random) -> Task:
    """Renamed/restated plus reordered lines and change orders: the round-80
    composite evasion. Rename defeats the structural key; reordering defeated
    the positional money comparison before exact one-to-one tolerant
    multiset alignment (DECISIONS.md R34/R35)."""
    t = renamed(t, delta, rng)
    rng.shuffle(t.payapp.lines)
    rng.shuffle(t.context.change_orders)
    return _resign(t)


def legacy_sorted_vector_close(a: Task, b: Task, tol: float = C.DEFAULT_TOL) -> bool:
    """The rejected R34 sorted-position comparison, for positive-control proof.

    This helper is instrumentation only. It is not used by the detector; it
    demonstrates that the crossover fixtures really are the class R35 closes.
    """
    x, y = C.money_vector(a), C.money_vector(b)
    return len(x) == len(y) and all(abs(u - v) <= tol for u, v in zip(x, y, strict=False))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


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
    detector_path = ROOT / "forge" / "src" / "plumb_forge" / "contamination.py"
    script_path = ROOT / "forge" / "scripts" / "contamination_audit.py"
    out: dict = {
        "what": "False alarms and planted-leak detection for "
                "plumb_forge.contamination. Regenerate with "
                "forge/scripts/contamination_audit.py.",
        "artifact_schema": "plumb.contamination_audit/2",
        "provenance": {
            "detector_version": C.DETECTOR_VERSION,
            "generated_by": "forge/scripts/contamination_audit.py",
            "generated_from_commit": _git_commit(),
            "detector_module": "forge/src/plumb_forge/contamination.py",
            "detector_module_sha256": _sha256_file(detector_path),
            "audit_script_sha256": _sha256_file(script_path),
            "structured_regeneration": {
                "image_rendering": "omitted",
                "image_hash_sentinel": "",
                "why_sound": "render_app uses a separate content-seeded RNG and consumes no generator-stream randomness, and the contamination monitor reads no image field; payapp/context draws and signatures are unchanged",
            },
        },
        "benchmark": {"seed": 777, "n": len(bench)},
        "tol_dollars": C.DEFAULT_TOL,
        "clean": {}, "planted": {}, "rejected_rounded_bucket_key": {},
        "positive_control_coverage": {
            "reorder_rename": [],
            "sorted_vector_crossover": [],
            "zero_value_padding_subset": [],
            "copied_noise_subset": [],
            "tolerance_boundary": [],
            "zero_row_replacement_subset": [],
        },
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
        if mode == "composite_reorder_rename":
            out["positive_control_coverage"]["reorder_rename"] = [
                f"{mode}@{d:g}" for d in DELTAS]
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
    # R35 positive controls. Each is schema-valid; the two padding controls use
    # oracle-valid PASS sources and report how many padded copies remain PASS.
    pass_head = [t for t in bench if not t.expected.exceptions][:N_PLANT]
    crossover_pairs = [C.sorted_vector_crossover_fixture(t, i)
                       for i, t in enumerate(head)]
    crossover_sources = [x for x, _ in crossover_pairs]
    crossover_copies = [x for _, x in crossover_pairs]
    r = C.report(crossover_copies, crossover_sources)
    key = "sorted_vector_crossover@40c"
    out["planted"][key] = {
        "n": len(crossover_pairs), "exact_overlap": r["exact_overlap"],
        "near_duplicates_caught": r["near_duplicates"],
        "legacy_sorted_vector_caught": sum(
            1 for src, copy in crossover_pairs
            if legacy_sorted_vector_close(src, copy)),
        "oracle_validity": "schema-valid detector-algebra fixture; not oracle-valid by construction",
    }
    out["positive_control_coverage"]["sorted_vector_crossover"] = [key]

    from plumb_forge.verify import verify_task
    boundary = [C.plant_tolerance_boundary_copy(t, i)
                for i, t in enumerate(pass_head)]
    r = C.report(boundary, pass_head)
    key = "tolerance_boundary@100"
    out["planted"][key] = {
        "n": len(boundary), "exact_overlap": r["exact_overlap"],
        "near_duplicates_caught": r["near_duplicates"],
        "oracle_valid_pass": sum(
            1 for t in boundary if not verify_task(t).exceptions),
    }
    out["positive_control_coverage"]["tolerance_boundary"] = [key]

    zero_replaced_pairs = [C.plant_zero_replaced_noise_copy(
        t, pass_head[(i + 7) % len(pass_head)], i)
        for i, t in enumerate(pass_head)]
    zero_replaced_sources = [x for x, _ in zero_replaced_pairs]
    zero_replaced_copies = [x for _, x in zero_replaced_pairs]
    r = C.report(zero_replaced_copies, zero_replaced_sources)
    key = "zero_row_replacement_subset@recomputed"
    out["planted"][key] = {
        "n": len(zero_replaced_pairs), "exact_overlap": r["exact_overlap"],
        "near_duplicates_caught": r["near_duplicates"],
        "oracle_valid_pass": sum(
            1 for t in zero_replaced_copies if not verify_task(t).exceptions),
        "oracle_valid_source_pass": sum(
            1 for t in zero_replaced_sources if not verify_task(t).exceptions),
    }
    out["positive_control_coverage"]["zero_row_replacement_subset"] = [key]

    zero_padded = [C.plant_zero_padded_copy(t, i)
                   for i, t in enumerate(pass_head)]
    r = C.report(zero_padded, pass_head)
    key = "zero_value_padding_subset@0"
    out["planted"][key] = {
        "n": len(zero_padded), "exact_overlap": r["exact_overlap"],
        "near_duplicates_caught": r["near_duplicates"],
        "oracle_valid_pass": sum(
            1 for t in zero_padded if not verify_task(t).exceptions),
    }
    out["positive_control_coverage"]["zero_value_padding_subset"] = [key]

    noise_padded = []
    for i, t in enumerate(pass_head):
        noise = pass_head[(i + 7) % len(pass_head)]
        noise_padded.append(C.plant_noise_padded_copy(t, noise, i))
    r = C.report(noise_padded, pass_head)
    key = "copied_noise_subset@recomputed"
    out["planted"][key] = {
        "n": len(noise_padded), "exact_overlap": r["exact_overlap"],
        "near_duplicates_caught": r["near_duplicates"],
        "oracle_valid_pass": sum(
            1 for t in noise_padded if not verify_task(t).exceptions),
    }
    out["positive_control_coverage"]["copied_noise_subset"] = [key]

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
