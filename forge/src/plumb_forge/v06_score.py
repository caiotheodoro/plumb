"""v0.6 controls, parsing and scoring utilities."""

from __future__ import annotations

import itertools
import json
import re
from collections import Counter
from typing import Iterable

from .schema import ExceptionType, Exception_, Severity, Verdict
from .score import score_located, score_predictions, summarize, summarize_located
from .v06_spec import TAXONOMY_V06

IDS = list(TAXONOMY_V06)
HIGH_IDS = [k for k, v in TAXONOMY_V06.items() if v["severity"] == "HIGH"]


def exc(t: str, line: str = "packet") -> Exception_:
    sev = Severity(TAXONOMY_V06[t]["severity"])
    return Exception_(type=ExceptionType(t), severity=sev, line=line,
                      observed="control", corrected="control", citation="control", correction="control")


def verdict_for(ids: Iterable[str]) -> Verdict:
    xs = [exc(x) for x in ids]
    return Verdict(verdict="FLAG" if xs else "PASS", exceptions=xs)


def control_prediction(name: str, train_constant: list[str] | None = None,
                       modal_constant: list[str] | None = None) -> Verdict:
    if name == "always_pass":
        return verdict_for([])
    if name == "flag_all":
        return verdict_for(IDS)
    if name == "flag_high":
        return verdict_for(HIGH_IDS)
    if name == "constant_train_best":
        return verdict_for(train_constant or [])
    if name == "constant_modal":
        return verdict_for(modal_constant or [])
    raise ValueError(f"unknown constant control {name}")


def scan_context_only_predict(task) -> Verdict:
    """Execute the frozen context-only control on structured metadata.

    This deliberately reads no page image and no gold label. It preserves the
    historical ``context_only`` semantics: change-order applied/approved
    metadata plus current-due/waiver coverage metadata. It is a reconciliation
    ablation, not a vision competitor and not evidence of document reading.
    """
    ids = []
    if any(co.applied_amount > co.approved_amount + 0.005
           for co in task.context.change_orders):
        ids.append("CO_EXCEEDED")
    if task.payapp.current_due > task.context.waiver_amount + 0.005:
        ids.append("WAIVER_MISSING")
    return verdict_for(ids)


def parse_completion(raw: str) -> Verdict | None:
    """Parse the frozen JSON answer. No repair, no model-generated fields guessed."""
    try:
        obj = json.loads(raw)
    except Exception:
        # A completion may wrap JSON in whitespace only; anything else is a miss.
        m = re.fullmatch(r"\s*(\{.*\})\s*", raw or "", flags=re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(1))
        except Exception:
            return None
    if not isinstance(obj, dict) or obj.get("verdict") not in ("PASS", "FLAG"):
        return None
    rows = obj.get("exceptions")
    if not isinstance(rows, list):
        return None
    out = []
    try:
        for row in rows:
            typ = ExceptionType(row["type"])
            if typ.value not in TAXONOMY_V06:
                return None
            sev = Severity(row["severity"])
            out.append(Exception_(type=typ, severity=sev,
                                  line=str(row.get("line", "")),
                                  observed=str(row.get("observed", "")),
                                  corrected=str(row.get("corrected", "")),
                                  citation=str(row.get("citation", "")),
                                  correction=str(row.get("correction", ""))))
    except Exception:
        return None
    return Verdict(verdict=obj["verdict"], exceptions=out)


def score_one(task, predicted: Verdict | None) -> dict:
    base = score_predictions(task.expected, predicted)
    loc = score_located(task.expected, predicted)
    row = dict(base)
    row.update(loc)
    row["gold_types"] = sorted(e.type.value for e in task.expected.exceptions)
    row["predicted_types"] = sorted(e.type.value for e in predicted.exceptions) if predicted else []
    row["gold_verdict"] = task.expected.verdict
    return row


def summarize_rows(rows: list[dict]) -> dict:
    out = summarize(rows)
    out.update(summarize_located(rows))
    out["output_type_histogram"] = {"+".join(k) if k else "<empty>": v for k, v in Counter(tuple(r["predicted_types"]) for r in rows).items()}
    return out


def constant_candidates() -> list[tuple[str, ...]]:
    out = [()]
    for k in range(1, 4):
        out.extend(itertools.combinations(IDS, k))
    return out


def select_train_constant(tasks: list) -> dict:
    """Select the frozen train constant: verdict accuracy, then fewer ids,
    then lexicographic id list. Uses gold labels only on the train split."""
    best = None
    rows = []
    for cand in constant_candidates():
        pred = verdict_for(cand)
        correct = 0
        for t in tasks:
            predicted_flag = bool(pred.exceptions)
            gold_flag = bool(t.expected.exceptions)
            correct += int(predicted_flag == gold_flag)
        acc = correct / len(tasks)
        key = (acc, -len(cand), tuple(reversed(cand)))
        rows.append({"ids": list(cand), "verdict_accuracy": acc})
        if best is None or (acc, -len(cand), tuple(chr(255) + x for x in cand)) == key:
            pass
        # simpler deterministic comparison: accuracy desc, count asc, ids asc
        if best is None or (acc > best[0] or
                            (acc == best[0] and len(cand) < len(best[1])) or
                            (acc == best[0] and len(cand) == len(best[1]) and cand < best[1])):
            best = (acc, cand)
    return {"ids": list(best[1]), "train_verdict_accuracy": best[0],
            "selection_rule": "verdict_accuracy desc, fewer emitted ids, lexicographic id list",
            "n_train": len(tasks), "candidate_rows": rows}


def modal_constant_from_predictions(predictions: list[Verdict | None]) -> dict:
    """Frozen materialization algorithm: most common exact sorted type tuple;
    ties by fewer ids then lexicographic tuple. No gold is read."""
    counter = Counter()
    for p in predictions:
        if p is None:
            key = tuple()
        else:
            key = tuple(sorted(e.type.value for e in p.exceptions))
        counter[key] += 1
    best = sorted(counter.items(), key=lambda z: (-z[1], len(z[0]), z[0]))[0]
    return {"ids": list(best[0]), "count": best[1], "algorithm": "modal exact sorted type tuple; tie fewer ids then lexicographic"}


def stability_audit_rows(primary_records: list[dict], repeat_records: list[dict], n: int = 40) -> dict:
    """Frozen deterministic-output repeat audit over the first answered prompts.

    Inputs are raw run-record dictionaries. No completion is repaired. Exact
    raw disagreement and parsed-verdict disagreement are both reported; the
    audit is descriptive if fewer than ``n`` answered pairs exist.
    """
    rep = {r["task_id"]: r for r in repeat_records}
    pairs = []
    for r in primary_records:
        if len(pairs) >= n:
            break
        q = rep.get(r["task_id"])
        if q is None or r.get("transport_failed") or q.get("transport_failed"):
            continue
        raw_same = r.get("raw_completion", "") == q.get("raw_completion", "")
        p1 = parse_completion(r.get("raw_completion", ""))
        p2 = parse_completion(q.get("raw_completion", ""))
        types1 = tuple(sorted(e.type.value for e in p1.exceptions)) if p1 else None
        types2 = tuple(sorted(e.type.value for e in p2.exceptions)) if p2 else None
        pairs.append({"task_id": r["task_id"], "raw_same": raw_same,
                      "parsed_type_tuple_same": types1 == types2,
                      "primary_types": list(types1) if types1 else [],
                      "repeat_types": list(types2) if types2 else []})
    answered = len(pairs)
    raw_diff = sum(not x["raw_same"] for x in pairs)
    type_diff = sum(not x["parsed_type_tuple_same"] for x in pairs)
    return {"schema": "plumb.v06_stability/1", "requested_n": n, "answered_pairs": answered,
            "raw_disagreements": raw_diff, "parsed_type_disagreements": type_diff,
            "raw_disagreement_rate": raw_diff / answered if answered else None,
            "parsed_type_disagreement_rate": type_diff / answered if answered else None,
            "underpowered": answered < n,
            "detection_note": "40 independent pairs detect a 10% flip rate with probability at least about 0.985 under independence; fewer pairs are descriptive only.",
            "rows": pairs}
