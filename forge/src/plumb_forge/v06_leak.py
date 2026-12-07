"""v0.6 nuisance leakage audit: single-field and multi-field probes."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .schema import ExceptionType, Task
from .v06_spec import DIRECT_EVIDENCE_EXEMPTIONS, LEAK_BOUND, NUISANCE_FIELDS


# Fields that are direct evidence for a particular class are not nuisance
# covariates for that class. They remain in the probe for other classes.
CLASS_DIRECT_FIELD_EXEMPTIONS = {
    ExceptionType.WAIVER_MISSING.value: {"current_due_bucket", "waiver_amount_bucket", "waiver_present"},
    ExceptionType.PRIOR_PAYMENT_ERROR.value: {"prior_payment_ratio_bucket", "current_due_bucket"},
}

CLASSES = [
    ExceptionType.MATH_ERROR, ExceptionType.OVERPAYMENT, ExceptionType.CO_EXCEEDED,
    ExceptionType.TOTAL_MISMATCH, ExceptionType.RETAINAGE_ERROR,
    ExceptionType.PRIOR_PAYMENT_ERROR, ExceptionType.WAIVER_MISSING,
    ExceptionType.DOUBLE_COUNT, ExceptionType.PERCENT_INCONSISTENT,
]


def bucket(v: float, width: float) -> int:
    return int(math.floor(v / width))


def extract_rows(tasks: list[Task], metas: list[dict]) -> list[dict]:
    """Build frozen nuisance features. Direct evidentiary pairs are excluded."""
    by_seed: dict[int, list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        by_seed[t.seed].append(i)
    size_decile = {}
    due_decile = {}
    waiver_decile = {}
    for seed, idxs in by_seed.items():
        for field, values, out in (
            ("application_size", [metas[i]["application_size"] for i in idxs], size_decile),
            ("current_due", [metas[i]["current_due"] for i in idxs], due_decile),
            ("waiver_amount", [metas[i]["waiver_amount"] for i in idxs], waiver_decile),
        ):
            order = sorted(zip(values, idxs))
            for rank, (_, idx) in enumerate(order):
                out[idx] = min(9, int(10 * rank / max(1, len(order))))
    rows = []
    for i, (t, m) in enumerate(zip(tasks, metas)):
        types = {e.type for e in t.expected.exceptions}
        row = {
            "task_index": i,
            "task_id": t.task_id,
            "seed": t.seed,
            "application_size_decile": size_decile[i],
            "line_count": m["line_count"],
            "change_order_count": m["change_order_count"],
            "state": m["state"],
            "template_id": m["template_id"],
            "waiver_present": int(m["waiver_present"]),
            "prior_payment_ratio_bucket": min(9, max(0, bucket(m["prior_payment_ratio"], 0.1))),
            "cents_digit_pair_bucket": m["cents_digit_pair"],
            "first_line_position_bucket": m.get("first_line_position_bucket", "0"),
            "difficulty_decile": min(9, int(float(m["difficulty"]) * 10)),
            "current_due_bucket": due_decile[i],
            "waiver_amount_bucket": waiver_decile[i],
            "types": types,
        }
        rows.append(row)
    return rows


def encode_features(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    fields = list(NUISANCE_FIELDS)
    cats = {}
    for f in fields:
        vals = sorted({str(r[f]) for r in rows})
        cats[f] = {v: k for k, v in enumerate(vals)}
    x = np.array([[float(cats[f][str(r[f])]) for f in fields] for r in rows], dtype=float)
    return x, fields


def signed_gap(y: np.ndarray, pred: np.ndarray) -> float:
    pos = y == 1
    neg = ~pos
    if not pos.any() or not neg.any():
        return 0.0
    return float((pred[pos] == 1).mean() - (pred[neg] == 1).mean())


def best_single_train(x: np.ndarray, y: np.ndarray, fields: list[str]) -> dict:
    """Best signed single-threshold probe.

    Features are contiguous integer encodings, so exact cumulative bincounts
    replace an outer loop over rows. Complementing a binary probe negates its
    signed gap, so both directions are covered by one pass.
    """
    best = {"score": -1e9, "field": None, "threshold": None, "direction": 1}
    npos = int((y == 1).sum()); nneg = int((y == 0).sum())
    if not npos or not nneg:
        return best
    for j in range(x.shape[1]):
        codes = x[:, j].astype(int)
        k = int(codes.max()) + 1
        tot = np.bincount(codes, minlength=k).astype(float)
        pos = np.bincount(codes, weights=y, minlength=k).astype(float)
        present = np.flatnonzero(tot)
        if len(present) <= 1:
            continue
        # Candidate c values are the original sorted unique encoded values.
        cp = np.cumsum(pos); ct = np.cumsum(tot)
        for c in present:
            high_pos = npos - cp[c]
            high_neg = nneg - (ct[c] - cp[c])
            gap_high = high_pos / npos - high_neg / nneg
            if gap_high > best["score"]:
                best = {"score": float(gap_high), "field": fields[j], "threshold": float(c), "direction": 1}
            if -gap_high > best["score"]:
                best = {"score": float(-gap_high), "field": fields[j], "threshold": float(c), "direction": -1}
    return best


def apply_single(x: np.ndarray, fields: list[str], rule: dict) -> np.ndarray:
    if rule.get("field") is None:
        return np.zeros(len(x), dtype=int)
    j = fields.index(rule["field"])
    return ((x[:, j] > rule["threshold"]).astype(int) if rule["direction"] == 1
            else (x[:, j] <= rule["threshold"]).astype(int))


@dataclass
class Node:
    pred: int
    prob: float = 0.0
    feature: int | None = None
    threshold: float | None = None
    left: object | None = None
    right: object | None = None


def _gini(y):
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return p * (1 - p)


def build_tree(x: np.ndarray, y: np.ndarray, depth: int = 0, max_depth: int = 3,
               min_leaf: int = 30) -> Node:
    prob = float(y.mean()) if len(y) else 0.0
    pred = int(prob >= 0.5)
    node = Node(pred=pred, prob=prob)
    if depth >= max_depth or len(y) < 2 * min_leaf or y.min() == y.max():
        return node
    parent = _gini(y) * len(y)
    best = None
    for j in range(x.shape[1]):
        codes = x[:, j].astype(int)
        present = np.unique(codes)
        if len(present) <= 1:
            continue
        vals = present
        if len(vals) > 16:
            vals = np.unique(np.quantile(vals, np.linspace(0.05, 0.95, 15)))
        k = int(codes.max()) + 1
        tot = np.bincount(codes, minlength=k).astype(float)
        pos = np.bincount(codes, weights=y, minlength=k).astype(float)
        cp = np.cumsum(pos); ct = np.cumsum(tot)
        for cf in vals[:-1]:
            c = int(cf)
            nl = int(ct[c]); nr = len(y) - nl
            if nl < min_leaf or nr < min_leaf:
                continue
            pl = cp[c]; pr = float(y.sum() - pl)
            gl = (pl / nl) * (1 - pl / nl) if nl else 0.0
            gr = (pr / nr) * (1 - pr / nr) if nr else 0.0
            impurity = gl * nl + gr * nr
            gain = parent - impurity
            if best is None or gain > best[0]:
                left = x[:, j] <= float(cf)
                best = (gain, j, float(cf), left)
    if best is None or best[0] <= 1e-12:
        return node
    _, j, c, left = best
    node.feature = j
    node.threshold = c
    node.left = build_tree(x[left], y[left], depth + 1, max_depth, min_leaf)
    node.right = build_tree(x[~left], y[~left], depth + 1, max_depth, min_leaf)
    return node


def tree_predict(node: Node, x: np.ndarray) -> np.ndarray:
    out = np.zeros(len(x), dtype=int)
    for i, row in enumerate(x):
        n = node
        while n.feature is not None:
            n = n.left if row[n.feature] <= n.threshold else n.right
        out[i] = n.pred
    return out


def tree_predict_proba(node: Node, x: np.ndarray) -> np.ndarray:
    out = np.zeros(len(x), dtype=float)
    for i, row in enumerate(x):
        n = node
        while n.feature is not None:
            n = n.left if row[n.feature] <= n.threshold else n.right
        out[i] = n.prob
    return np.clip(out, 0.02, 0.98)


def weighted_signed_gap(y: np.ndarray, pred: np.ndarray, propensity: np.ndarray) -> float:
    pos = y == 1
    neg = ~pos
    if not pos.any() or not neg.any():
        return 0.0
    wp = 1.0 / np.maximum(propensity[pos], 1e-9)
    wn = 1.0 / np.maximum(1.0 - propensity[neg], 1e-9)
    tpr = float((wp * (pred[pos] == 1)).sum() / wp.sum())
    fpr = float((wn * (pred[neg] == 1)).sum() / wn.sum())
    return tpr - fpr


def exact_signflip_positive(values: list[float]) -> dict:
    """Exact 2^20 sign-flip positive-mean p under the stated symmetry model."""
    v = np.array(values, dtype=float)
    n = len(v)
    obs = v.mean()
    if n > 24:
        raise ValueError("exact enumeration capped at 24 seeds")
    total = 1 << n
    bits = np.arange(total, dtype=np.uint64)[:, None]
    signs = 1.0 - 2.0 * ((bits >> np.arange(n, dtype=np.uint64)) & 1).astype(float)
    means = signs @ v / n
    count = int((means >= obs - 1e-15).sum())
    return {"observed_mean": float(obs), "p": count / total,
            "assignments": total, "exact_under": "sign symmetry/exchangeability", "finite_correction": "none; full enumeration includes the observed assignment"}


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda z: z[1])
    m = len(items)
    adj = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, (m - rank) * p)
        running = max(running, val)
        adj[name] = running
    return adj


def _audit_one_class(args) -> tuple[str, dict, float | None, float | None, bool]:
    """Audit one exception class. Top-level for deterministic process pooling."""
    cls, x, fields, y, seeds, seed_index, exact_signflips = args
    single_vals = []
    multi_vals = []
    reweighted_single_vals = []
    reweighted_multi_vals = []
    single_rules = []
    exempt = CLASS_DIRECT_FIELD_EXEMPTIONS.get(cls.value, set())
    use_cols = [j for j, f in enumerate(fields) if f not in exempt]
    xc = x[:, use_cols]
    fieldsc = [f for f in fields if f not in exempt]
    for hold in seeds:
        test = seed_index[hold]
        train = np.array([i for s in seeds if s != hold for i in seed_index[s]], dtype=int)
        rule = best_single_train(xc[train], y[train], fieldsc)
        pred = apply_single(xc[test], fieldsc, rule)
        single_vals.append(signed_gap(y[test], pred))
        single_rules.append({"held_out_seed": hold, **rule, "heldout_signed_tpr_minus_fpr": single_vals[-1]})
        tree = build_tree(xc[train], y[train], max_depth=3, min_leaf=max(20, len(train) // 200))
        predm = tree_predict(tree, xc[test])
        multi_vals.append(signed_gap(y[test], predm))
        prop = tree_predict_proba(tree, xc[test])
        reweighted_single_vals.append(weighted_signed_gap(y[test], pred, prop))
        reweighted_multi_vals.append(weighted_signed_gap(y[test], predm, prop))
    def summarize(vals):
        arr = np.array(vals, dtype=float)
        mean = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        sem = sd / math.sqrt(len(arr)) if arr.size else 0.0
        upper = mean + 3.10 * sem
        return {"values": vals, "mean": mean, "sd": sd, "min": float(arr.min()),
                "max": float(arr.max()), "approx_student_t_upper_bonferroni": upper,
                "upper_pass": upper <= LEAK_BOUND}
    ss = summarize(single_vals)
    ms = summarize(multi_vals)
    rss = summarize(reweighted_single_vals)
    rms = summarize(reweighted_multi_vals)
    if exact_signflips:
        sp = exact_signflip_positive(single_vals)["p"]
        mp = exact_signflip_positive(multi_vals)["p"]
    else:
        sp = mp = None
    result = {
        "direct_field_exemptions": sorted(exempt),
        "probe_fields": fieldsc,
        "single_field": {**ss, "rules": single_rules, "signflip_p": sp},
        "multi_field_depth3_tree": {**ms, "signflip_p": mp},
        "inverse_probability_reweighted_fallback": {
            "single_field": rss, "multi_field_depth3_tree": rms,
            "interpretation": "descriptive sensitivity diagnostic only, not boundedness validation; the same tree supplies discrimination and propensity scores, categorical fields are ordinally encoded, and several covariates are post-injection consequences",
            "both_upper_pass": rss["upper_pass"] and rms["upper_pass"],
        },
    }
    return cls.value, result, sp, mp, ss["upper_pass"] and ms["upper_pass"]


def audit_leak(tasks: list[Task], metas: list[dict], exact_signflips: bool = True) -> dict:
    rows = extract_rows(tasks, metas)
    x, fields = encode_features(rows)
    seeds = sorted({r["seed"] for r in rows})
    seed_index = {s: np.array([i for i, r in enumerate(rows) if r["seed"] == s], dtype=int) for s in seeds}
    result_classes = {}
    all_sign_p_single = {}
    all_sign_p_multi = {}
    bounded = True
    payloads = []
    for cls in CLASSES:
        y = np.array([1 if cls in r["types"] else 0 for r in rows], dtype=int)
        payloads.append((cls, x, fields, y, seeds, seed_index, exact_signflips))
    # Four worker processes match the frozen shared-VM cap. Output order is
    # restored by class name, so process scheduling does not alter artifacts.
    import multiprocessing as mp
    with mp.Pool(min(4, len(payloads))) as pool:
        results = pool.map(_audit_one_class, payloads, chunksize=1)
    for cls_name, result, sp, mpv, class_bounded in sorted(results, key=lambda z: z[0]):
        result_classes[cls_name] = result
        all_sign_p_single[cls_name] = sp
        all_sign_p_multi[cls_name] = mpv
        bounded = bounded and class_bounded
    return {
        "schema": "plumb.leak_audit_v06/1",
        "n_tasks": len(tasks),
        "seeds": seeds,
        "nuisance_fields": NUISANCE_FIELDS,
        "direct_evidence_exemptions": DIRECT_EVIDENCE_EXEMPTIONS,
        "class_direct_field_exemptions": {k: sorted(v) for k, v in CLASS_DIRECT_FIELD_EXEMPTIONS.items()},
        "classes": result_classes,
        "holm_signflip_single": holm_adjust({k: v for k, v in all_sign_p_single.items() if v is not None}),
        "holm_signflip_multi": holm_adjust({k: v for k, v in all_sign_p_multi.items() if v is not None}),
        "bound": LEAK_BOUND,
        "boundedness_rule": "approximate Student-t simultaneous upper <=0.10 for every class, both probes; conservative critical 3.10 for 18 one-sided statements at df=19",
        "verdict": "BOUNDED" if bounded else "NOT_BOUNDED",
        "approximation_limitation": "Student-t intervals are approximate; exact sign-flip analyses assume sign symmetry/exchangeability and are sensitivity analyses, not distribution-free proof.",
    }
