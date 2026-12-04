"""Answer-independent controls for a model row (docs/DECISIONS.md R15, A).

A model row's score says little until it is set beside what the same
score would be if the answers did not depend on the forms. Three controls,
all computed from the row's own parsed answers and the task files:

  constant_modal     the model's most frequent answer, given to every form
  constant_train_k   the k taxonomy ids that score best on the training
                     split, given to every form (k = 1, 2, 3)
  shuffled           the row's answers dealt to its forms at random

`control_block(tasks, preds)` works for any list of tasks and parsed
predictions; nothing in it knows which model, prompt or benchmark version
produced them.
"""

from __future__ import annotations

import itertools
from collections import Counter

import numpy as np

from plumb_forge.schema import ExceptionType as T
from plumb_forge.schema import Task, Verdict
from plumb_forge.score import score_predictions, summarize

from . import floors as F
from .gap import BOOT_SEED, RESAMPLES
from .lmrow import _metrics, contrast, holm

PERMUTATIONS = 10_000
PERMUTATION_SEED = 11
UNPARSED = "<unparsed>"
# Chosen on the training split (seed 4242, position seed 304) and nowhere
# else; `best_constants` recomputes them. docs/DECISIONS.md R15.
TRAIN_CONSTANTS = {
    1: ("MATH_ERROR",),
    2: ("MATH_ERROR", "TOTAL_MISMATCH"),
    3: ("CO_EXCEEDED", "MATH_ERROR", "TOTAL_MISMATCH"),
}
KEYS = ("severity_weighted_recall", "verdict_accuracy", "flag_rate",
        "precision", "false_positives_per_task")


def constant(types: tuple[str, ...]) -> Verdict:
    """One answer naming `types`, with the taxonomy's severities."""
    return F._verdict([F._bare(T(t)) for t in types])


def best_constants(train: list[Task], sizes=(1, 2, 3)) -> dict:
    """For each k, the k taxonomy ids with the highest severity-weighted
    recall on `train`. Ties keep the alphabetically first set."""
    out = {}
    ids = sorted(t.value for t in T)
    for k in sizes:
        best, best_sw = None, -1.0
        for sub in itertools.combinations(ids, k):
            v = constant(sub)
            sw = summarize([score_predictions(t.expected, v)
                            for t in train])["severity_weighted_recall"]
            if sw > best_sw + 1e-12:
                best, best_sw = sub, sw
        out[k] = {"types": best, "train_severity_weighted_recall": round(best_sw, 4)}
    return out


def answer_key(p: Verdict | None) -> tuple[str, ...]:
    """What an answer says, ignoring `line` and order: the sorted taxonomy
    ids it names. A parse miss is its own answer."""
    if p is None:
        return (UNPARSED,)
    return tuple(sorted(e.type.value for e in p.exceptions))


def modal_answer(preds: list[Verdict | None]) -> tuple[tuple[str, ...], Verdict | None, int]:
    """(key, the most frequent exact answer with that key as the model
    wrote it, count of the key). Ties go to the first key in sorted
    order. Uses no gold."""
    counts = Counter(answer_key(p) for p in preds)
    top = max(counts.values())
    key = min(k for k, c in counts.items() if c == top)
    if key == (UNPARSED,):
        return key, None, top
    exact = Counter(p.model_dump_json() for p in preds
                    if p is not None and answer_key(p) == key)
    m = max(exact.values())
    text = min(t for t, c in exact.items() if c == m)
    return key, Verdict.model_validate_json(text), top


def shuffled_null(tasks: list[Task], preds: list[Verdict | None],
                  permutations: int = PERMUTATIONS,
                  seed: int = PERMUTATION_SEED) -> dict:
    """The row's answers permuted across its forms. One-sided p-values:
    (1 + #{permuted >= observed}) / (1 + permutations)."""
    texts = [None if p is None else p.model_dump_json() for p in preds]
    distinct = sorted({t for t in texts if t is not None}) + (
        [None] if None in texts else [])
    index = {t: i for i, t in enumerate(distinct)}
    ans = np.array([index[t] for t in texts])
    n, d = len(tasks), len(distinct)
    caught = np.zeros((d, n))
    ok = np.zeros((d, n))
    total = np.zeros(n)
    for i, t in enumerate(distinct):
        p = None if t is None else Verdict.model_validate_json(t)
        for j, task in enumerate(tasks):
            r = score_predictions(task.expected, p)
            caught[i, j] = r["caught"]
            total[j] = r["total"]
            ok[i, j] = float(bool(r["parsed"])
                             and (r["emitted"] > 0) == (r["total"] > 0))
    cols = np.arange(n)
    den = total.sum()

    def stats(a):
        sw = caught[a, cols].sum() / den if den > 0 else 1.0
        return sw, ok[a, cols].mean()

    obs_sw, obs_v = stats(ans)
    rng = np.random.default_rng(seed)
    sw = np.empty(permutations)
    va = np.empty(permutations)
    for k in range(permutations):
        sw[k], va[k] = stats(rng.permutation(ans))

    def block(obs, null):
        return {"observed": round(float(obs), 4),
                "null_mean": round(float(null.mean()), 4),
                "null_95": [round(float(np.percentile(null, 2.5)), 4),
                            round(float(np.percentile(null, 97.5)), 4)],
                "p_one_sided": round(float(
                    (1 + (null >= obs - 1e-12).sum()) / (1 + permutations)), 6)}
    return {"permutations": permutations, "seed": seed,
            "distinct_parsed_answers": d - (None in index),
            "severity_weighted_recall": block(obs_sw, sw),
            "verdict_accuracy": block(obs_v, va)}


def control_block(tasks: list[Task], preds: list[Verdict | None]) -> dict:
    m, rows = _metrics(tasks, preds)
    key, exact, count = modal_answer(preds)
    cm, cm_rows = _metrics(tasks, [exact] * len(tasks))
    out = {
        "n": len(tasks),
        "n_flag": sum(1 for t in tasks if t.expected.exceptions),
        "model": {k: m[k] for k in KEYS + ("parse_rate",)},
        "constant_modal": {
            "answer_types": list(key), "share_of_answers": round(count / len(preds), 4),
            **{k: cm[k] for k in KEYS},
            "model_minus_constant": contrast(rows, cm_rows)},
    }
    for k, types in TRAIN_CONSTANTS.items():
        c, c_rows = _metrics(tasks, [constant(types)] * len(tasks))
        out[f"constant_train_{k}"] = {
            "answer_types": list(types), **{x: c[x] for x in KEYS},
            **({"model_minus_constant": contrast(rows, c_rows)} if k == 3 else {})}
    out["shuffled"] = shuffled_null(tasks, preds)
    return out


__all__ = ["TRAIN_CONSTANTS", "PERMUTATIONS", "PERMUTATION_SEED", "BOOT_SEED",
           "RESAMPLES", "answer_key", "best_constants", "constant",
           "control_block", "holm", "modal_answer", "shuffled_null"]
