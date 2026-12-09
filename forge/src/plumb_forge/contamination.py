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
         money field agrees within `tol` dollars, with per-line and
         per-change-order amount tuples aligned as exact one-to-one tolerant
         multisets (no tuple is used twice and tuple order is irrelevant).
         Tolerant comparisons use exact decimal arithmetic, so the inclusive
         written boundary cannot be lost to floating-point prefilter rounding.
   (a) survives any edit to amounts; (b) survives renamed descriptions and
   edits to state or difficulty. The choice of keys was settled by
   measurement (docs/DECISIONS.md, contamination entry): both flag 0 of 1000
   benchmark tasks against each published train set and against 2000 fresh
   independent tasks, and catch 50/50 planted copies at $0.01, $1 and $50.
   A key that rounds amounts to $100 buckets was rejected: it caught 0/50
   copies whose fields were each moved by up to $50.

   Round-34 sorted those tuples before flattening a vector. That was
   permutation-invariant but not a multiset alignment: when two tuples were
   close enough for within-tolerance perturbations to change their sorted
   order, the vector comparison could pair the wrong tuples. Round-35
   replaces that vector comparison with bipartite one-to-one tolerant
   multiset alignment. See docs/DECISIONS.md R34/R35.

   Shape-changing padding is handled separately. Exact zero-only schedule
   lines and zero-only change orders carry no monetary evidence, so they are
   ignored when the fixed summary fields match and the remaining non-zero
   money multisets align. Independently, when the complete non-zero
   line-money multiset of either payload is contained in the other's under
   the same one-to-one tolerant alignment, the pair is an embedded-copy
   near-duplicate even if totals were recomputed. Different raw shapes use
   that subset rule directly; equal raw shapes require the narrower witness
   that the extra non-zero rows exactly account for legitimate exact-zero
   rows replaced by noise. This catches copied structural noise without
   treating legitimate zero rows as evidence by themselves. Independent
   continuous money tuples keep the false-alarm rate at zero in the
   published clean audit.

3. Template overlap (reported, never enforced): share of eval tasks whose
   coarse key (type set, state, line count) occurs in train. This is high by
   design for a templated generator and is the honest context for "0 leaks".
"""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from decimal import Decimal
from functools import lru_cache

from .schema import Task

DEFAULT_TOL = 100.0
DETECTOR_VERSION = "2026-12-09.r36-exact-decimal-zero-replacement"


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
        tuple(sorted(ln.description for ln in task.payapp.lines)),
        min(9, int(task.difficulty * 10)),
    )


def _shape(task: Task) -> tuple[int, int]:
    return (len(task.payapp.lines), len(task.context.change_orders))


def summary_vector(task: Task) -> list[float]:
    """The fixed-position G702/context money fields used by rule 2(b)."""
    p, c = task.payapp, task.context
    return [p.completed_stored, p.less_retainage, p.prior_payments,
            p.current_due, c.contract_sum, c.waiver_amount]


def line_money_tuples(task: Task, *, nonzero_only: bool = False) -> list[tuple[float, ...]]:
    """Per-line money tuples, optionally without exact zero-only rows.

    A zero-only row is exactly `(0, 0, 0, 0)`. It is ignored only by the
    padding control, never treated as copied content in its own right.
    """
    out: list[tuple[float, ...]] = [(ln.contract_amount, ln.this_period, ln.cumulative, ln.balance)
           for ln in task.payapp.lines]
    if nonzero_only:
        out = [x for x in out if any(v != 0.0 for v in x)]
    return out


def change_order_money_tuples(task: Task, *, nonzero_only: bool = False) -> list[tuple[float, ...]]:
    """Per-change-order money tuples, optionally without exact zero rows."""
    out: list[tuple[float, ...]] = [(co.approved_amount, co.applied_amount)
           for co in task.context.change_orders]
    if nonzero_only:
        out = [x for x in out if any(v != 0.0 for v in x)]
    return out


def money_vector(task: Task) -> list[float]:
    """Canonical order-invariant money vector fingerprint.

    This sorted vector is retained for fingerprints and the rejected rounded
    key audit. It is **not** the near-duplicate decision procedure: sorted
    positions are not a one-to-one alignment when perturbations change tuple
    order. `money_match_kind` performs that alignment exactly.
    """
    v = summary_vector(task)
    line_parts = sorted(line_money_tuples(task))
    co_parts = sorted(change_order_money_tuples(task))
    for part in line_parts:
        v += list(part)
    for part in co_parts:
        v += list(part)
    return v


@lru_cache(maxsize=100_000)
def _decimal_value(x: float) -> Decimal:
    """The exact decimal written by Python/JSON for a finite float.

    Money fields are serialized as decimal dollars. Comparing those decimal
    values directly makes the inclusive tolerance boundary exact: unlike a
    floating-point expression such as `x - tol`, decimal subtraction cannot
    round inward at exactly $100. `repr`/`str` of a float is the shortest
    decimal that round-trips to it, which is also the written value for the
    cent-precision figures this schema carries.
    """
    return Decimal(str(x))


def _money_close(x: float, y: float, tol: float) -> bool:
    return abs(_decimal_value(x) - _decimal_value(y)) <= _decimal_value(tol)


def _tuple_close(a: tuple[float, ...], b: tuple[float, ...], tol: float) -> bool:
    return len(a) == len(b) and all(_money_close(x, y, tol) for x, y in zip(a, b, strict=False))


def _adjacent_matches(small: list[tuple[float, ...]],
                      big: list[tuple[float, ...]], tol: float) -> list[list[int]]:
    """Candidate big indices for each small tuple, ordered deterministically.

    Only the first coordinate is used as an indexing prefilter; the edge test
    remains exact across every coordinate. Sorting is solely an implementation
    index and never assigns a pair by sorted position.
    """
    order = sorted(range(len(big)), key=lambda j: (_decimal_value(big[j][0]), big[j], j))
    keys = [_decimal_value(big[j][0]) for j in order]
    tol_decimal = _decimal_value(tol)
    adjacency: list[list[int]] = []
    for row in small:
        center = _decimal_value(row[0])
        lo = bisect_left(keys, center - tol_decimal)
        hi = bisect_right(keys, center + tol_decimal)
        adjacency.append([order[k] for k in range(lo, hi)
                          if _tuple_close(row, big[order[k]], tol)])
    return adjacency


def _covers_all(small: list[tuple[float, ...]], big: list[tuple[float, ...]],
                tol: float) -> bool:
    """True iff every tuple in `small` has its own tolerant partner in `big`.

    This is exact bipartite matching (Kuhn's augmenting-path algorithm), not
    greedy sorted-position comparison. The existential alignment is the
    contract semantics: a copy has a correct alignment even when another
    ordering of the tuples would not.
    """
    if len(small) > len(big):
        return False
    adjacency = _adjacent_matches(small, big, tol)
    match_right: dict[int, int] = {}

    def augment(left: int, seen: set[int]) -> bool:
        for right in adjacency[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in match_right or augment(match_right[right], seen):
                match_right[right] = left
                return True
        return False

    matched = 0
    # Fewer candidates first is a deterministic optimization only; maximum
    # bipartite matching does not depend on this order for correctness.
    for left in sorted(range(len(small)), key=lambda i: (len(adjacency[i]), i)):
        if augment(left, set()):
            matched += 1
    return matched == len(small)


def _multiset_close(a: list[tuple[float, ...]], b: list[tuple[float, ...]],
                    tol: float) -> bool:
    return len(a) == len(b) and _covers_all(a, b, tol)


def _multiset_contained(small: list[tuple[float, ...]], big: list[tuple[float, ...]],
                        tol: float) -> bool:
    return bool(small) and len(small) <= len(big) and _covers_all(small, big, tol)


def _summary_close(a: Task, b: Task, tol: float) -> bool:
    return all(_money_close(x, y, tol)
               for x, y in zip(summary_vector(a), summary_vector(b), strict=False))


def _canonical_or_zero_padded_match(a: Task, b: Task, tol: float) -> str | None:
    """Shape rule 2(b), plus the zero-only padding control.

    Equal raw shapes retain the registered contract exactly: every fixed
    summary field and every line/change-order tuple must align within `tol`.
    When raw shapes differ, exact zero-only rows/orders are ignored only for
    this check; the fixed summaries and the complete non-zero multisets must
    still align. Thus a legitimate zero row cannot create a match by itself,
    but it cannot hide a copied non-zero payload either.
    """
    if not _summary_close(a, b, tol):
        return None
    la, lb = line_money_tuples(a), line_money_tuples(b)
    ca, cb = change_order_money_tuples(a), change_order_money_tuples(b)
    if len(la) == len(lb) and len(ca) == len(cb):
        if (_multiset_close(la, lb, tol) and _multiset_close(ca, cb, tol)):
            return "canonical_tolerant_multiset"
        return None
    if _shape(a) == _shape(b):
        return None
    laz, lbz = (line_money_tuples(a, nonzero_only=True),
                line_money_tuples(b, nonzero_only=True))
    caz, cbz = (change_order_money_tuples(a, nonzero_only=True),
                change_order_money_tuples(b, nonzero_only=True))
    if (laz and len(laz) == len(lbz) and len(caz) == len(cbz)
            and _multiset_close(laz, lbz, tol)
            and _multiset_close(caz, cbz, tol)):
        return "zero_padded_tolerant_multiset"
    return None


def _embedded_line_subset_match(a: Task, b: Task, tol: float) -> bool:
    """One complete non-zero line payload embedded in the other.

    The control does not require the summary fields to agree, because non-zero
    copied structural noise normally forces totals to be recomputed. Requiring
    the *complete* smaller payload (not merely one shared line) keeps the rule
    task-level; zero-only rows are excluded because they carry no monetary
    identity.

    Different raw shapes use the subset rule directly. Equal raw shapes are
    admitted only for the narrower zero-replacement witness: the side with
    fewer non-zero rows must have exactly the additional exact zero rows whose
    positions the other side can occupy with non-zero noise. Since the raw
    line counts are equal, that zero-count accounting is exact rather than a
    loose partial-overlap rule.
    """
    la = line_money_tuples(a, nonzero_only=True)
    lb = line_money_tuples(b, nonzero_only=True)
    if not la or not lb:
        return False
    if len(la) == len(lb):
        # Equal-size non-zero payloads add nothing to the canonical rule when
        # raw shapes are equal. When raw shapes differ they can still be a
        # multiset embedded under padding, as in R35.
        if _shape(a) == _shape(b):
            return False
        return _multiset_contained(la, lb, tol)

    small, big = (la, lb) if len(la) < len(lb) else (lb, la)
    if _shape(a) != _shape(b):
        return _multiset_contained(small, big, tol)

    raw_a = line_money_tuples(a)
    raw_b = line_money_tuples(b)
    zero_a = sum(1 for row in raw_a if not any(v != 0.0 for v in row))
    zero_b = sum(1 for row in raw_b if not any(v != 0.0 for v in row))
    zero_small, zero_big = ((zero_a, zero_b) if len(la) < len(lb)
                            else (zero_b, zero_a))
    # Equal raw line counts make this identity exact:
    #   len(big_nonzero) - len(small_nonzero)
    #   == zero_small - zero_big.
    # Requiring it (and at least one disappearing legitimate zero row) means
    # the embedded payload is explained specifically by replacement of exact
    # zero rows, not by an unconstrained equal-shape subset rule.
    if zero_small <= zero_big:
        return False
    if len(big) - len(small) != zero_small - zero_big:
        return False
    return _multiset_contained(small, big, tol)


def money_match_kind(a: Task, b: Task, tol: float = DEFAULT_TOL) -> str | None:
    """The money-rule match kind between two tasks, or None.

    `canonical_tolerant_multiset` is the registered equal-shape rule.
    `zero_padded_tolerant_multiset` is the shape-changing zero-padding
    control added in R35. `embedded_line_subset` is the subset control:
    direct for different raw shapes, and restricted to exact zero-row
    replacement when raw shapes are equal (R36).
    """
    kind = _canonical_or_zero_padded_match(a, b, tol)
    if kind is not None:
        return kind
    if _embedded_line_subset_match(a, b, tol):
        return "embedded_line_subset"
    return None


def _train_line_index(train: list[Task]) -> tuple[list[tuple[Decimal, tuple[float, ...], int]], list[Decimal]]:
    entries: list[tuple[Decimal, tuple[float, ...], int]] = []
    for i, task in enumerate(train):
        for row in line_money_tuples(task, nonzero_only=True):
            entries.append((_decimal_value(row[0]), row, i))
    entries.sort(key=lambda x: (x[0], x[1], x[2]))
    return entries, [x[0] for x in entries]


def _embedded_candidates(index: list[tuple[Decimal, tuple[float, ...], int]],
                         keys: list[Decimal], task: Task, tol: float) -> set[int]:
    """Train indices with at least one exact tolerant line-tuple edge.

    If a complete payload containment exists, at least one such edge exists,
    so this prefilter is semantics-preserving while avoiding an all-pairs
    matching scan.
    """
    out: set[int] = set()
    tol_decimal = _decimal_value(tol)
    for row in line_money_tuples(task, nonzero_only=True):
        center = _decimal_value(row[0])
        lo = bisect_left(keys, center - tol_decimal)
        hi = bisect_right(keys, center + tol_decimal)
        for _, other, train_index in index[lo:hi]:
            if _tuple_close(row, other, tol):
                out.add(train_index)
    return out


def near_duplicates(train: list[Task], eval_tasks: list[Task],
                    tol: float = DEFAULT_TOL) -> list[str]:
    """Eval task ids with a near-duplicate in train (rule 2 above)."""
    keys = {structural_key(t) for t in train}
    index, index_keys = _train_line_index(train)
    out = []
    for t in eval_tasks:
        if structural_key(t) in keys:
            out.append(t.task_id)
            continue
        hit = False
        # Summary-dependent rules are cheap to scan because independent tasks
        # almost never pass the six-field summary prefilter; tuple matching is
        # reached only after that prefilter or for a tiny candidate set below.
        for other in train:
            if _canonical_or_zero_padded_match(other, t, tol) is not None:
                hit = True
                break
        if not hit:
            for i in _embedded_candidates(index, index_keys, t, tol):
                if _embedded_line_subset_match(train[i], t, tol):
                    hit = True
                    break
        if hit:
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
    positional money comparison; exact one-to-one tolerant multiset
    alignment must still catch it. Positive control for the round-80 evasion class."""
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


def plant_zero_padded_copy(task: Task, seed: int = 0) -> Task:
    """Copy `task` and insert exact zero-only schedule/change-order rows.

    On an oracle-valid PASS source the padded copy remains oracle-valid PASS:
    the zero row contributes nothing to either schedule total and its missing
    prior cumulative reads as zero. Before R35 the changed shape made both
    exact and near detection miss the copied non-zero payload.
    """
    from .schema import ChangeOrder, SOVLine
    t = task.model_copy(deep=True)
    t.task_id = task.task_id + "-zeropaddedcopy"
    desc = f"Zero-value padding {seed}"
    while desc in {ln.description for ln in t.payapp.lines}:
        desc += "x"
    t.payapp.lines.insert(1, SOVLine(
        description=desc, contract_amount=0.0, percent_complete=0.0,
        this_period=0.0, cumulative=0.0, balance=0.0))
    t.context.prior_cumulative[desc] = 0.0
    number = f"CO-ZERO-{seed}"
    while number in {co.number for co in t.context.change_orders}:
        number += "x"
    t.context.change_orders.append(ChangeOrder(
        number=number, approved_amount=0.0, applied_amount=0.0))
    t.signature = signature_of(t)
    return t


def plant_noise_padded_copy(task: Task, noise_task: Task, seed: int = 0) -> Task:
    """Copy `task`, embed its payload, and add copied non-zero structural noise.

    One schedule line and one change order are copied from `noise_task`, the
    line is renamed to a fresh description, and the G702 totals are recomputed
    so the padded form can remain oracle-valid. The complete original non-zero
    line payload is still embedded and must be caught by the subset control.
    """
    from .schema import ChangeOrder
    t = task.model_copy(deep=True)
    t.task_id = task.task_id + "-noisepaddedcopy"
    noise = noise_task.payapp.lines[seed % len(noise_task.payapp.lines)].model_copy(deep=True)
    old_desc = noise.description
    prior = noise_task.context.prior_cumulative.get(old_desc, 0.0)
    existing = {ln.description for ln in t.payapp.lines}
    noise.description = f"Copied structural noise {seed}"
    while noise.description in existing:
        noise.description += "x"
    t.context.prior_cumulative[noise.description] = prior
    t.payapp.lines.append(noise)

    if noise_task.context.change_orders:
        co = noise_task.context.change_orders[seed % len(noise_task.context.change_orders)].model_copy(deep=True)
        numbers = {x.number for x in t.context.change_orders}
        co.number = f"{co.number}-COPY-{seed}"
        while co.number in numbers:
            co.number += "x"
    else:
        co = ChangeOrder(number=f"CO-NOISE-{seed}", approved_amount=0.0,
                         applied_amount=0.0)
    t.context.change_orders.append(co)

    # Recompute the summary rows that non-zero noise changes. These are the
    # same oracle equations as CONTRACTS §3 for the v0.2/v0.3 rounding rule;
    # the audit's PASS fixture is a v0.2 seed-777 task.
    c, p = t.context, t.payapp
    c.contract_sum = round(sum(ln.contract_amount for ln in p.lines), 2)
    p.completed_stored = round(sum(ln.cumulative for ln in p.lines), 2)
    p.less_retainage = round(p.completed_stored * c.retainage_pct, 2)
    p.current_due = round(p.completed_stored - p.less_retainage - p.prior_payments, 2)
    c.waiver_amount = p.current_due
    t.signature = signature_of(t)
    return t


def plant_tolerance_boundary_copy(task: Task, seed: int = 0) -> Task:
    """An oracle-valid copy with one line exactly at the inclusive $100 edge.

    The first line's contract amount and balance move by exactly +$100, the
    contract-sum total is recomputed, and descriptions/state/difficulty are
    changed so only exact tolerant money alignment can catch the copy. This
    fixture exercises the written decimal boundary rather than an approximate
    floating-point prefilter boundary.
    """
    t = task.model_copy(deep=True)
    t.task_id = task.task_id + f"-boundarycopy{seed}"
    line = t.payapp.lines[0]
    line.contract_amount = round(line.contract_amount + DEFAULT_TOL, 2)
    line.balance = round(line.contract_amount - line.cumulative, 2)
    t.context.contract_sum = round(t.context.contract_sum + DEFAULT_TOL, 2)

    names: dict[str, str] = {}
    for line in t.payapp.lines:
        names.setdefault(line.description, f"Boundary item {len(names) + 1}")
        line.description = names[line.description]
    t.context.prior_cumulative = {
        names.get(k, k): v for k, v in t.context.prior_cumulative.items()}
    t.context.state = "ZZ"
    t.difficulty = round(1.0 - t.difficulty, 2)
    t.signature = signature_of(t)
    return t


def plant_zero_replaced_noise_copy(task: Task, noise_task: Task, seed: int = 0) -> tuple[Task, Task]:
    """Return `(zero_rows_source, same_shape_copy)` for zero-row replacement.

    The source first gains one exact zero-only schedule row and one exact
    zero-only change order, both of which are oracle-neutral. The copy then
    replaces those zero rows in place with internally coherent non-zero noise
    copied from `noise_task`, keeping raw line/change-order counts unchanged
    while retaining every original non-zero source schedule line. Totals are
    recomputed and descriptions/state/difficulty are changed. This is the
    combined zero-padding/subset evasion: the raw shapes are equal, but the
    smaller non-zero payload is complete and its missing rows are exactly the
    legitimate zero rows replaced by noise.
    """
    from .schema import ChangeOrder, SOVLine

    src = task.model_copy(deep=True)
    src.task_id = task.task_id + f"-zerosource{seed}"
    zero_desc = f"Legitimate zero row {seed}"
    while zero_desc in {ln.description for ln in src.payapp.lines}:
        zero_desc += "x"
    src.payapp.lines.insert(1, SOVLine(
        description=zero_desc, contract_amount=0.0, percent_complete=0.0,
        this_period=0.0, cumulative=0.0, balance=0.0))
    src.context.prior_cumulative[zero_desc] = 0.0
    zero_co_number = f"CO-LEGIT-ZERO-{seed}"
    while zero_co_number in {co.number for co in src.context.change_orders}:
        zero_co_number += "x"
    src.context.change_orders.append(ChangeOrder(
        number=zero_co_number, approved_amount=0.0, applied_amount=0.0))
    src.signature = signature_of(src)

    copy = src.model_copy(deep=True)
    copy.task_id = task.task_id + f"-zeroreplacedcopy{seed}"

    noise_line = noise_task.payapp.lines[seed % len(noise_task.payapp.lines)].model_copy(deep=True)
    noise_prior = noise_task.context.prior_cumulative.get(noise_line.description, 0.0)
    noise_desc = f"Replacement structural noise {seed}"
    existing = {ln.description for ln in copy.payapp.lines}
    while noise_desc in existing:
        noise_desc += "x"
    copy.context.prior_cumulative[noise_desc] = noise_prior
    zero_index = next(i for i, line in enumerate(copy.payapp.lines)
                      if line.description == zero_desc)
    noise_line.description = noise_desc
    copy.payapp.lines[zero_index] = noise_line

    zero_co_index = next(i for i, co in enumerate(copy.context.change_orders)
                         if co.number == zero_co_number)
    if noise_task.context.change_orders:
        noise_co = noise_task.context.change_orders[
            seed % len(noise_task.context.change_orders)].model_copy(deep=True)
        if noise_co.approved_amount == 0.0 and noise_co.applied_amount == 0.0:
            noise_co.approved_amount = round(1000.0 + seed, 2)
    else:
        noise_co = ChangeOrder(number=f"CO-NOISE-{seed}",
                               approved_amount=round(1000.0 + seed, 2),
                               applied_amount=0.0)
    noise_co.number = f"CO-REPLACEMENT-{seed}"
    while noise_co.number in {co.number for i, co in enumerate(copy.context.change_orders)
                              if i != zero_co_index}:
        noise_co.number += "x"
    copy.context.change_orders[zero_co_index] = noise_co

    # Recompute the oracle-visible totals changed by non-zero replacement
    # noise, using the same v0.2/v0.3 rounding equations as the PASS fixtures.
    c, p = copy.context, copy.payapp
    c.contract_sum = round(sum(ln.contract_amount for ln in p.lines), 2)
    p.completed_stored = round(sum(ln.cumulative for ln in p.lines), 2)
    p.less_retainage = round(p.completed_stored * c.retainage_pct, 2)
    p.current_due = round(p.completed_stored - p.less_retainage - p.prior_payments, 2)
    c.waiver_amount = p.current_due

    # Rename every row consistently with prior-cumulative keys, then defeat
    # the remaining structural-key fields.
    names: dict[str, str] = {}
    for line in copy.payapp.lines:
        names.setdefault(line.description, f"Zero-replaced item {len(names) + 1}")
        line.description = names[line.description]
    copy.context.prior_cumulative = {
        names.get(k, k): v for k, v in copy.context.prior_cumulative.items()}
    copy.context.state = "ZZ"
    copy.difficulty = round(1.0 - copy.difficulty, 2)

    src.signature = signature_of(src)
    copy.signature = signature_of(copy)
    return src, copy


def sorted_vector_crossover_fixture(task: Task, seed: int = 0) -> tuple[Task, Task]:
    """Return `(source, copy)` for the within-tolerance sorted-order evasion.

    The source is schema-valid but deliberately not oracle-valid: two line
    tuples are close in the first sort coordinate and far apart in another.
    The copy moves each first coordinate by $40 (< tol), which reverses the
    tuples' lexicographic sorted order. A positional sorted-vector comparison
    pairs the wrong tuples and misses; exact one-to-one multiset alignment
    pairs each tuple with its source and catches. This fixture isolates the
    detector algebra; it is not presented as a valid pay application.
    """
    import random as _random
    src = task.model_copy(deep=True)
    src.task_id = task.task_id + f"-crossoversource{seed}"
    if len(src.payapp.lines) < 2:
        raise ValueError("crossover fixture needs at least two schedule lines")
    base = 100000.0 + 1000.0 * seed
    vals = [
        (base, 5000.0, 10000.0),
        (base + 50.0, 30000.0, 50000.0),
    ]
    for line, (contract, this_period, cumulative) in zip(src.payapp.lines[:2], vals, strict=False):
        line.contract_amount = contract
        line.this_period = this_period
        line.cumulative = cumulative
        line.balance = round(contract - cumulative, 2)
        line.percent_complete = round(cumulative / contract, 3)
    src.signature = signature_of(src)

    copy = src.model_copy(deep=True)
    copy.task_id = task.task_id + f"-crossovercopy{seed}"
    copy.payapp.lines[0].contract_amount = round(
        copy.payapp.lines[0].contract_amount + 40.0, 2)
    copy.payapp.lines[1].contract_amount = round(
        copy.payapp.lines[1].contract_amount - 40.0, 2)
    rng = _random.Random(seed)
    names: dict[str, str] = {}
    for line in copy.payapp.lines:
        names.setdefault(line.description, f"Crossover item {len(names) + 1}")
        line.description = names[line.description]
    copy.context.prior_cumulative = {
        names.get(k, k): v for k, v in copy.context.prior_cumulative.items()}
    rng.shuffle(copy.payapp.lines)
    rng.shuffle(copy.context.change_orders)
    copy.context.state = "ZZ"
    copy.difficulty = round(1.0 - copy.difficulty, 2)
    copy.signature = signature_of(copy)
    return src, copy


def plant_stale_signature_copy(task: Task) -> Task:
    """A verbatim copy of `task` whose stored signature is wrong. Positive
    control for 'the monitor recomputes instead of trusting the field'."""
    t = task.model_copy(deep=True)
    t.task_id = task.task_id + "-stalecopy"
    t.signature = "0" * 64
    return t
