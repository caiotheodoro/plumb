"""Rule-program ceiling for the text track (docs/DECISIONS.md R10).

A short program that reads ONLY the text payload a language model is given
(`textpayload.render_payload`) - never the Task object, never gold - parses
it with regular expressions and applies the nine checks of CONTRACTS.md §3
in exact `Decimal` arithmetic. It is the comparator that says how much of
the text track needs a model at all: whatever this scores, a model row on
the same payload is bounded by it in usefulness, and a text-track score
near it shows parsing plus arithmetic, not judgement.

Decimal half-up rounding is used on purpose; the oracle (`verify`) uses
binary floats and Python's `round`. Where the two disagree the task is
listed by the report, not hidden: that is a gold-integrity finding.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

from plumb_forge.schema import Exception_, Verdict
from plumb_forge.schema import ExceptionType as T
from plumb_forge.verify import _SEV

CENT = Decimal("0.01")
TOL = Decimal("0.005")


def _d(s: str) -> Decimal:
    return Decimal(s.replace(",", "").strip())


def _field(text: str, label: str) -> Decimal:
    m = re.search(rf"^{re.escape(label)}\s*(-?[\d,]+\.\d+)\s*$", text, re.M)
    if not m:
        raise ValueError(f"payload has no {label!r}")
    return _d(m.group(1))


def _exc(t: T, line: str) -> Exception_:
    return Exception_(type=t, severity=_SEV[t], line=line, observed="",
                      corrected="", citation="", correction="")


def parse_payload(text: str) -> dict:
    head, rest = text.split("SCHEDULE OF VALUES (G703)\n", 1)
    sov, rest = rest.split("\n\nCHANGE ORDERS\n", 1)
    cos, waiver = rest.split("\n\nWAIVER COVERAGE:", 1)
    lines = []
    for row in sov.splitlines()[1:]:
        c = [x.strip() for x in row.split(" | ")]
        lines.append({"description": c[1], "contract": _d(c[2]),
                      "percent": Decimal(c[3]),
                      "prior": None if c[4] == "n/a" else _d(c[4]),
                      "this_period": _d(c[5]), "cumulative": _d(c[6]),
                      "balance": _d(c[7])})
    orders = []
    for row in cos.splitlines():
        m = re.match(r"CO (\S+) \| approved (\S+) \| applied (\S+)$", row)
        if m:
            orders.append((m.group(1), _d(m.group(2)), _d(m.group(3))))
    return {
        "contract_sum": _field(head, "1. Original contract sum:"),
        "completed": _field(head, "2. Total completed + stored:"),
        "rate": _field(head, "Retainage rate:"),
        "retainage": _field(head, "4. Less retainage:"),
        "prior_payments": _field(head, "6. Less prior payments:"),
        "due": _field(head, "8. Current payment due:"),
        "lines": lines, "orders": orders, "waiver": _d(waiver),
    }


def check_payload(text: str) -> Verdict:
    a = parse_payload(text)
    out: list[Exception_] = []
    for ln in a["lines"]:
        prior = ln["prior"] if ln["prior"] is not None else Decimal(0)
        # Two checks, two exceptions: the oracle reports each failed
        # identity on a line separately.
        if abs(ln["this_period"] - (ln["cumulative"] - prior)) > TOL:
            out.append(_exc(T.MATH_ERROR, ln["description"]))
        if abs(ln["balance"] - (ln["contract"] - ln["cumulative"])) > TOL:
            out.append(_exc(T.MATH_ERROR, ln["description"]))
        if ln["cumulative"] > ln["contract"] + TOL:
            out.append(_exc(T.OVERPAYMENT, ln["description"]))
        if ln["percent"] > 1:
            out.append(_exc(T.PERCENT_OVERSTATED, ln["description"]))
    if abs(sum(ln["contract"] for ln in a["lines"]) - a["contract_sum"]) > TOL:
        out.append(_exc(T.TOTAL_MISMATCH, "G702 (1)"))
    if abs(sum(ln["cumulative"] for ln in a["lines"]) - a["completed"]) > TOL:
        out.append(_exc(T.TOTAL_MISMATCH, "G702 (2)"))
    want = (a["completed"] * a["rate"]).quantize(CENT, ROUND_HALF_UP)
    if abs(a["retainage"] - want) > TOL:
        out.append(_exc(T.RETAINAGE_ERROR, "G702 (4)"))
    if abs(a["due"] - (a["completed"] - a["retainage"] - a["prior_payments"])) > TOL:
        out.append(_exc(T.PRIOR_PAYMENT_ERROR, "G702 (8)"))
    for number, approved, applied in a["orders"]:
        if applied > approved + TOL:
            out.append(_exc(T.CO_EXCEEDED, f"CO {number}"))
    seen: dict[str, int] = {}
    for ln in a["lines"]:
        seen[ln["description"]] = seen.get(ln["description"], 0) + 1
    out += [_exc(T.DOUBLE_COUNT, d) for d, k in seen.items() if k > 1]
    if a["due"] > a["waiver"] + TOL:
        out.append(_exc(T.WAIVER_MISSING, "waivers"))
    return Verdict(verdict="FLAG" if out else "PASS", exceptions=out)
