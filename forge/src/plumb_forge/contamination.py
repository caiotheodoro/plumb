"""Contamination monitoring per CONTRACTS.md §5.

Three checks, from strict to coarse:

1. Exact: SHA-256 signature over the pay-app and context fields, RECOMPUTED
   from the fields on both sides. The stored `signature` attribute is never
   trusted: a verbatim benchmark task with a stale stored hash used to pass.

2. Near-duplicate: exact hashes of continuous random amounts are zero by
   construction, so a one-cent edit of a benchmark task defeated check 1.
   Two tasks are near-duplicates when either
     (a) they share a structural key - exception-type set, state, line count,
         description set, difficulty decile - or
     (b) they have the same shape (line and change-order counts) and every
         money field agrees within `tol` dollars, compared on an
         order-invariant canonical vector (per-line and per-change-order
         amount tuples are sorted before comparison).
   (a) survives any edit to amounts; (b) survives renamed descriptions and
   edits to state or difficulty. The choice of keys was settled by
   measurement (docs/DECISIONS.md, contamination entry): both flag 0 of 1000
   benchmark tasks against each published train set and against 2000 fresh
   independent tasks, and catch 50/50 planted copies at $0.01, $1 and $50.
   A key that rounds amounts to $100 buckets was rejected: it caught 0/50
   copies whose fields were each moved by up to $50.

   Order-invariance was added after the round-80 adversarial probe showed
   the composition of the two single transformations evaded both rules:
   renaming descriptions defeats (a) and reordering lines defeated the
   position-dependent money comparison in (b), so a reorder+rename copy of
   a benchmark task passed undetected. Sorting the per-line and
   per-change-order amount tuples makes (b) permutation-invariant while
   keeping the multiset comparison exact: two tasks still must agree on
   every amount within `tol`, so continuous random amounts keep the false
   alarm rate at zero. See docs/DECISIONS.md R34.

3. Template overlap (reported, never enforced): share of eval tasks whose
   coarse key (type set, state, line count) occurs in train. This is high by
   design for a templated generator and is the honest context for "0 leaks".
"""

from __future__ import annotations

import hashlib
import json

from .schema import Task

DEFAULT_TOL = 100.0


def signature_of(task: Task) -> str:
    """Recompute the content signature (same bytes as generate.signature)."""
    data = {"payapp": task.payapp.model_dump(mode="json"),
            "ctx": task.context.model_dump(mode="json")}
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_train_index(tasks: list[Task]) -> dict[str, str]:
    return {signature_of(t): t.task_id for t in tasks}


def probe(index: dict[str, str], eval_tasks: list[Task]) -> dict:
    leaked = [t.task_id for t in eval_tasks if signature_of(t) in index]
    return {"leaked": leaked, "n_leaked": len(leaked), "n_eval": len(eval_tasks)}


def split_overlap(train: list[Task], eval_tasks: list[Task]) -> int:
    return len(probe(build_train_index(train), eval_tasks)["leaked"])


def _types(task: Task) -> tuple[str, ...]:
    return tuple(sorted(e.type.value for e in task.expected.exceptions))


def template_key(task: Task) -> tuple:
    return (_types(task), task.context.state, len(task.payapp.lines))


def structural_key(task: Task) -> tuple:
    return template_key(task) + (
        tuple(sorted(l.description for l in task.payapp.lines)),
        min(9, int(task.difficulty * 10)),
    )


def _shape(task: Task) -> tuple[int, int]:
    return (len(task.payapp.lines), len(task.context.change_orders))


def money_vector(task: Task) -> list[float]:
    """Canonical order-invariant money vector.

    Summary fields sit in fixed positions; the per-line and per-change-order
    amount tuples are sorted before flattening, so the comparison is
    invariant to reordering lines or change orders. Sorting loses only the
    permutation, never a value: a match still requires the same multiset of
    amounts within `tol`, which continuous random amounts keep at measure
    zero for independent tasks.
    """
    p, c = task.payapp, task.context
    v = [p.completed_stored, p.less_retainage, p.prior_payments,
         p.current_due, c.contract_sum, c.waiver_amount]
    line_parts = sorted((l.contract_amount, l.this_period, l.cumulative,
                         l.balance) for l in p.lines)
    co_parts = sorted((co.approved_amount, co.applied_amount)
                      for co in c.change_orders)
    for part in line_parts:
        v += list(part)
    for part in co_parts:
        v += list(part)
    return v


def _close(a: list[float], b: list[float], tol: float) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))


def near_duplicates(train: list[Task], eval_tasks: list[Task],
                    tol: float = DEFAULT_TOL) -> list[str]:
    """Eval task ids with a near-duplicate in train (rule 2 above)."""
    keys = {structural_key(t) for t in train}
    by_shape: dict[tuple[int, int], list[list[float]]] = {}
    for t in train:
        by_shape.setdefault(_shape(t), []).append(money_vector(t))
    out = []
    for t in eval_tasks:
        if structural_key(t) in keys:
            out.append(t.task_id)
            continue
        mv = money_vector(t)
        if any(_close(mv, other, tol) for other in by_shape.get(_shape(t), [])):
            out.append(t.task_id)
    return out


def template_overlap(train: list[Task], eval_tasks: list[Task]) -> float:
    if not eval_tasks:
        return 0.0
    keys = {template_key(t) for t in train}
    return sum(1 for t in eval_tasks if template_key(t) in keys) / len(eval_tasks)


def report(train: list[Task], eval_tasks: list[Task],
           tol: float = DEFAULT_TOL) -> dict:
    exact = probe(build_train_index(train), eval_tasks)
    near = near_duplicates(train, eval_tasks, tol)
    return {
        "n_train": len(train), "n_eval": len(eval_tasks),
        "exact_overlap": exact["n_leaked"],
        "near_duplicates": len(near),
        "template_overlap": template_overlap(train, eval_tasks),
        "tol": tol,
        "exact_ids": exact["leaked"], "near_ids": near,
    }


def plant_one_cent_copy(task: Task) -> Task:
    """A copy of `task` with one summary field moved by one cent and a
    correct fresh signature. Positive control for the near-duplicate check."""
    t = task.model_copy(deep=True)
    t.task_id = task.task_id + "-nearcopy"
    t.payapp.prior_payments = round(t.payapp.prior_payments + 0.01, 2)
    t.signature = signature_of(t)
    return t


def plant_composite_copy(task: Task, seed: int = 0) -> Task:
    """A copy of `task` with descriptions renamed, lines and change orders
    reordered, and state/difficulty changed: the composite reorder+rename
    evasion. Renaming defeats the structural key and reordering defeated the
    positional money comparison; the canonical order-invariant money vector
    must still catch it. Positive control for the round-80 evasion class."""
    import random as _random
    t = task.model_copy(deep=True)
    t.task_id = task.task_id + "-compositecopy"
    rng = _random.Random(seed)
    names: dict[str, str] = {}
    for line in t.payapp.lines:
        names.setdefault(line.description, f"Renamed item {len(names) + 1}")
        line.description = names[line.description]
    t.context.prior_cumulative = {
        names.get(k, k): v for k, v in t.context.prior_cumulative.items()}
    rng.shuffle(t.payapp.lines)
    rng.shuffle(t.context.change_orders)
    t.context.state = "ZZ"
    t.difficulty = round(1.0 - t.difficulty, 2)
    t.signature = signature_of(t)
    return t


def plant_stale_signature_copy(task: Task) -> Task:
    """A verbatim copy of `task` whose stored signature is wrong. Positive
    control for 'the monitor recomputes instead of trusting the field'."""
    t = task.model_copy(deep=True)
    t.task_id = task.task_id + "-stalecopy"
    t.signature = "0" * 64
    return t
