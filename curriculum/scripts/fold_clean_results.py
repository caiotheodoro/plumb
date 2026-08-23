#!/usr/bin/env python3
"""Fold equal-N clean evals + CIs into PATH_A_RESULTS.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs" / "PATH_A_RESULTS.json"
EVAL = ROOT / "curriculum" / "data" / "eval"


def row_from(run: str) -> dict | None:
    p = EVAL / f"eval-{run}.json"
    if not p.exists():
        return None
    art = json.loads(p.read_text())
    m = art["metrics"]
    n_train = None
    summ = Path(f"adapters/text-{run}/train_summary.json")
    # adapters live under curriculum/
    summ = ROOT / "curriculum" / f"adapters/text-{run}/train_summary.json"
    if summ.exists():
        n_train = json.loads(summ.read_text()).get("n_train")
    ivp = EVAL / f"intervals-{run}.json"
    iv = json.loads(ivp.read_text()) if ivp.exists() else {}
    return {
        "run": run,
        "n": art.get("n"),
        "n_train_split": n_train,
        "parse_rate": round(m["parse_rate"], 3),
        "severity_weighted_recall": round(m["severity_weighted_recall"], 3),
        "high_recall": round(m["high_recall"], 3),
        "precision": round(m["precision"], 3),
        "corrected_figure_exact_match": round(m["corrected_figure_exact_match"], 3),
        "ci95": {k: iv[k] for k in (
            "severity_weighted_recall", "precision", "corrected_figure_exact_match")
            if k in iv},
    }


def main() -> None:
    data = json.loads(RESULTS.read_text())
    runs = ["eq-handseeded", "eq-naive", "eq-mix", "eq-error",
            "eq-mockanchored", "eq-blend"]
    rows = []
    for r in runs:
        row = row_from(r)
        if row:
            rows.append(row)
            print(f"{r:20s} sw={row['severity_weighted_recall']:.3f} "
                  f"prec={row['precision']:.3f} exact={row['corrected_figure_exact_match']:.3f}")
        else:
            print(f"missing {r}")
    data["rows_equal_n_clean"] = rows
    data["date"] = "2026-08-22"
    # interpret
    by = {r["run"]: r for r in rows}
    notes = []
    if "eq-mix" in by and "eq-naive" in by:
        mix, naive = by["eq-mix"], by["eq-naive"]
        if mix["severity_weighted_recall"] > naive["severity_weighted_recall"]:
            notes.append("weak win: mix-constrained > naive Ornith on sw-recall (point).")
        else:
            notes.append("no weak win: mix-constrained did not beat naive Ornith on sw-recall.")
    if "eq-error" in by and "eq-handseeded" in by:
        err, hs = by["eq-error"], by["eq-handseeded"]
        if err["severity_weighted_recall"] >= hs["severity_weighted_recall"]:
            notes.append("strong win (point): error-targeted >= handseeded.")
        else:
            notes.append("no strong win: error-targeted did not reach hand-seeded.")
    if "eq-blend" in by and "eq-error" in by:
        if by["eq-error"]["severity_weighted_recall"] >= by["eq-blend"]["severity_weighted_recall"]:
            notes.append("super win (point): error-targeted >= blend.")
        else:
            notes.append("no super win: blend still at or above error-targeted.")
    notes.append("CIs in ci95; strong/super win only if intervals support it.")
    data["clean_protocol_interpretation"] = notes
    RESULTS.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {RESULTS}")
    print("notes:", notes)


if __name__ == "__main__":
    main()
