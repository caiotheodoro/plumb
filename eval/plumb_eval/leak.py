"""Multi-seed, held-out single-field leak audit (docs/DECISIONS.md R15, B).

`docs/V04.json` fits the best one-field threshold on the committed seed
and scores it on the same forms. That number is biased upward and is one
draw. This module asks the question a reader has: a rule `field > c` or
`field <= c` chosen on other generator seeds, how well does it separate a
class on a seed it has not seen? The unit of replication is the generator
seed. Nothing here is fitted on the seed it is scored on, except the
`in_sample` block, which is labelled.

Everything is computed from per-seed feature tables (the seven printed
fields of `cuetwin._FIELDS`, the two class labels, the four presence
cues), so the report can be rebuilt without generating a form.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from plumb_forge.schema import ExceptionType as T
from plumb_forge.schema import Task

from . import cuetwin

SEEDS = tuple((5101 + i, 5303 + i, 5404 + i) for i in range(10))
DESIGN_SEEDS = ((9101, 9303, 9404), (9102, 9304, 9405))
N = 1000
PREFIX = 20
VERSIONS = ("0.4", "0.5")
CLASSES = (T.CO_EXCEEDED.value, T.WAIVER_MISSING.value)
FIELDS = tuple(cuetwin._FIELDS)
BOUND = 0.10
FEATURE_SCHEMA = "plumb.leak_features/1"


def features(tasks: list[Task], seeds: tuple[int, int, int]) -> dict:
    """Columnar feature table for one generated file. No gold beyond the
    two class labels; no form content beyond the seven audited fields."""
    from plumb_forge.contamination import signature_of
    sig = [signature_of(t) for t in tasks]
    types = [cuetwin._types(t) for t in tasks]
    return {
        "schema": FEATURE_SCHEMA,
        "benchmark_version": tasks[0].benchmark_version,
        "seed": seeds[0], "position_seed": seeds[1], "cue_seed": seeds[2],
        "n": len(tasks),
        "signature_digest_sha256": hashlib.sha256(
            "".join(sig).encode()).hexdigest(),
        "prefix": {"n": PREFIX, "signature_digest_sha256": hashlib.sha256(
            "".join(sig[:PREFIX]).encode()).hexdigest()},
        "fields": {name: [round(float(f(t)), 2) for t in tasks]
                   for name, f in cuetwin._FIELDS.items()},
        "labels": {c: [int(c in ty) for ty in types] for c in CLASSES},
        "presence": {name: [int(bool(f(t))) for t in tasks]
                     for name, (_, f) in cuetwin.PRESENCE_CUES.items()},
    }


def check_features(ft: dict, version: str, seeds: tuple[int, int, int],
                   n: int = N) -> None:
    if (ft.get("schema") != FEATURE_SCHEMA
            or ft["benchmark_version"] != version
            or (ft["seed"], ft["position_seed"], ft["cue_seed"]) != tuple(seeds)
            or ft["n"] != n
            or set(ft["fields"]) != set(FIELDS)
            or set(ft["labels"]) != set(CLASSES)
            or set(ft["presence"]) != set(cuetwin.PRESENCE_CUES)
            or any(len(v) != n for k in ("fields", "labels", "presence")
                   for v in ft[k].values())):
        raise ValueError(f"feature table v{version} seeds {seeds}: wrong "
                         "identity or shape")
    for v in ft["fields"].values():
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
            raise ValueError(f"feature table v{version} seeds {seeds}: "
                             "non-finite value")


def fit_stump(x: dict[str, np.ndarray], y: np.ndarray) -> dict:
    """The rule `field > c` or `field <= c` with the largest TPR - FPR.
    Ties keep the first field in `FIELDS` order and the lowest cut."""
    y = np.asarray(y, bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    best = {"field": None, "cut": None, "direction": None, "j": -1.0}
    if not n_pos or not n_neg:
        return best
    for name in FIELDS:
        v = np.asarray(x[name], float)
        order = np.argsort(v, kind="stable")
        vs, ys = v[order], y[order]
        last = np.r_[vs[1:] != vs[:-1], True]  # last index of each value
        tp = np.cumsum(ys)[last] / n_pos       # P(x <= c | pos)
        fp = np.cumsum(~ys)[last] / n_neg
        j_le = tp - fp
        for direction, j in (("<=", j_le), (">", -j_le)):
            k = int(np.argmax(j))
            if j[k] > best["j"] + 1e-12:
                best = {"field": name, "cut": float(vs[last][k]),
                        "direction": direction, "j": float(j[k])}
    return best


def score_stump(rule: dict, x: dict[str, np.ndarray], y: np.ndarray) -> float:
    """Signed TPR - FPR of a fitted rule on other data."""
    y = np.asarray(y, bool)
    v = np.asarray(x[rule["field"]], float)
    fire = v > rule["cut"] if rule["direction"] == ">" else v <= rule["cut"]
    return float(fire[y].mean() - fire[~y].mean())


def _t_cdf(t: float, df: int) -> float:
    """Student-t CDF by numerical integration of the density."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    hi = abs(t)
    xs = np.linspace(0.0, hi, 20001)
    ys = c * (1 + xs ** 2 / df) ** (-(df + 1) / 2)
    area = float(((ys[1:] + ys[:-1]) / 2 * np.diff(xs)).sum())
    return 0.5 + area if t >= 0 else 0.5 - area


def _t_quantile(p: float, df: int) -> float:
    lo, hi = 0.0, 200.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2


def seed_summary(values: list[float]) -> dict:
    """Mean and two-sided 95% Student-t interval over generator seeds."""
    a = np.asarray(values, float)
    k = len(a)
    sd = float(a.std(ddof=1)) if k > 1 else 0.0
    half = _t_quantile(0.975, k - 1) * sd / math.sqrt(k) if k > 1 else 0.0
    return {"per_seed": [round(float(v), 4) for v in a],
            "mean": round(float(a.mean()), 4), "sd": round(sd, 4),
            "t_interval_95": [round(float(a.mean()) - half, 4),
                              round(float(a.mean()) + half, 4)],
            "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}


def paired_one_sided(a: list[float], b: list[float]) -> dict:
    """Paired t test over seeds, alternative mean(a - b) > 0."""
    d = np.asarray(a, float) - np.asarray(b, float)
    k = len(d)
    sd = float(d.std(ddof=1))
    t = float(d.mean()) / (sd / math.sqrt(k)) if sd > 0 else math.inf
    p = 0.0 if math.isinf(t) else 1.0 - _t_cdf(t, k - 1)
    return {"mean_difference": round(float(d.mean()), 4),
            "t": None if math.isinf(t) else round(t, 4), "df": k - 1,
            "p_one_sided": round(p, 6),
            "seeds_where_first_is_larger": int((d > 0).sum())}


def _arrays(ft: dict):
    x = {k: np.asarray(v, float) for k, v in ft["fields"].items()}
    y = {c: np.asarray(v, bool) for c, v in ft["labels"].items()}
    return x, y


def version_block(tables: list[dict]) -> dict:
    """Audit of one benchmark version over its seed tables."""
    data = [_arrays(ft) for ft in tables]
    k = len(data)
    out = {"classes": {}, "presence_cues": {}}
    for c in CLASSES:
        loso, rules = [], []
        for i in range(k):
            xs = {f: np.concatenate([data[j][0][f] for j in range(k) if j != i])
                  for f in FIELDS}
            ys = np.concatenate([data[j][1][c] for j in range(k) if j != i])
            rule = fit_stump(xs, ys)
            rules.append({"held_out_seed": tables[i]["seed"],
                          "field": rule["field"], "cut": round(rule["cut"], 2),
                          "direction": rule["direction"],
                          "fit_tpr_minus_fpr": round(rule["j"], 4)})
            loso.append(score_stump(rule, data[i][0], data[i][1][c]))
        fits = [fit_stump(data[i][0], data[i][1][c]) for i in range(k)]
        pairs = [score_stump(fits[i], data[j][0], data[j][1][c])
                 for i in range(k) for j in range(k) if i != j]
        out["classes"][c] = {
            "n_positive_per_seed": [int(data[i][1][c].sum()) for i in range(k)],
            "held_out_leave_one_seed_out": {
                **seed_summary(loso), "rules": rules,
                "what": "rule chosen on the other seeds pooled, signed "
                        "TPR - FPR on the held-out seed"},
            "held_out_seed_pairs": {
                "n_pairs": len(pairs),
                "mean": round(float(np.mean(pairs)), 4),
                "min": round(float(np.min(pairs)), 4),
                "max": round(float(np.max(pairs)), 4),
                "what": "rule chosen on one seed, scored on another"},
            "in_sample": {
                **seed_summary([f["j"] for f in fits]),
                "fields": [f["field"] for f in fits],
                "what": "rule chosen and scored on the same seed; biased "
                        "upward; the kind of number docs/V04.json reports"},
        }
    for name, (cls, _) in cuetwin.PRESENCE_CUES.items():
        js = []
        for ft in tables:
            y = np.asarray(ft["labels"][cls.value], bool)
            f = np.asarray(ft["presence"][name], bool)
            js.append(float(f[y].mean() - f[~y].mean()))
        out["presence_cues"][name] = {"class": cls.value, **seed_summary(js)}
    return out


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=lambda k: ps[k])
    m, run, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = round(run, 6)
    return out


def verdict(block: dict, paired: dict | None, p_holm: dict | None,
            other: dict | None) -> dict:
    """The R15 reading for one version. `paired`, `p_holm` and `other`
    (the v0.4 block) are given for v0.5 only."""
    over = {c: b["held_out_leave_one_seed_out"]["t_interval_95"][1]
            for c, b in block["classes"].items()}
    cues = {n: max(abs(b["t_interval_95"][0]), abs(b["t_interval_95"][1]))
            for n, b in block["presence_cues"].items()}
    bounded = (all(v <= BOUND for v in over.values())
               and all(v <= BOUND for v in cues.values()))
    out = {"bound": BOUND,
           "held_out_interval_upper_end": over,
           "presence_cue_interval_largest_abs_end": cues,
           "bounded": bounded}
    if paired is None:
        out["reading"] = "bounded" if bounded else "not bounded"
        return out
    reduced = (any(p < 0.05 for p in p_holm.values()) and all(
        block["classes"][c]["held_out_leave_one_seed_out"]["mean"]
        <= other["classes"][c]["held_out_leave_one_seed_out"]["mean"]
        for c in CLASSES))
    out["reading"] = ("bounded" if bounded else
                      "reduced, not bounded" if reduced else "not repaired")
    return out


def build_report(tables: dict[str, list[dict]]) -> dict:
    """`tables[version]` is the list of feature tables in `SEEDS` order."""
    for v in VERSIONS:
        if len(tables[v]) != len(SEEDS):
            raise ValueError(f"v{v}: {len(tables[v])} seed tables, "
                             f"expected {len(SEEDS)}")
        for ft, s in zip(tables[v], SEEDS):
            check_features(ft, v, s)
    a, b = tables["0.4"], tables["0.5"]
    for fa, fb in zip(a, b):
        if fa["labels"] != fb["labels"]:
            raise ValueError("v0.4 and v0.5 gold classes differ on seed "
                             f"{fa['seed']}; the comparison is not paired")
    blocks = {v: version_block(tables[v]) for v in VERSIONS}
    paired = {c: paired_one_sided(
        blocks["0.4"]["classes"][c]["held_out_leave_one_seed_out"]["per_seed"],
        blocks["0.5"]["classes"][c]["held_out_leave_one_seed_out"]["per_seed"])
        for c in CLASSES}
    p_holm = holm({c: paired[c]["p_one_sided"] for c in CLASSES})
    return {
        "what": "Held-out single-field leak audit of benchmark v0.4 and "
                "v0.5 over ten generator seeds that took no part in the "
                "design. Protocol: docs/DECISIONS.md R15, part B, frozen "
                "before any of these seeds was generated. Regenerate with "
                "`make leak-audit`.",
        "seeds": {"audit": [list(s) for s in SEEDS],
                  "design_excluded": [list(s) for s in DESIGN_SEEDS],
                  "n_per_seed": N, "partition": "benchmark",
                  "unit_of_replication": "generator seed"},
        "rule_family": {"fields": list(FIELDS),
                        "form": "field > c or field <= c",
                        "statistic": "TPR - FPR for the class"},
        "files": {v: [{"seed": ft["seed"],
                       "signature_digest_sha256": ft["signature_digest_sha256"]}
                      for ft in tables[v]] for v in VERSIONS},
        "v0.4": blocks["0.4"],
        "v0.5": blocks["0.5"],
        "paired_v0.4_minus_v0.5_held_out": {
            "per_class": paired, "p_holm": p_holm,
            "test": "paired t over seeds, one-sided (v0.4 larger)"},
        "reading": {
            "v0.4": verdict(blocks["0.4"], None, None, None),
            "v0.5": verdict(blocks["0.5"], paired, p_holm, blocks["0.4"]),
            "rule": "docs/DECISIONS.md R15 B: 'bounded' needs every "
                    "held-out interval upper end and every presence-cue "
                    "interval end within the bound; the bound was stated "
                    "before the seeds were generated"},
    }
