"""Text payload and prompt for a zero-shot language-model row (text track).

Protocol: docs/DECISIONS.md 2026-12-02 (R10). The payload prints every field
the oracle reads (prior cumulative per line, retainage %, change orders,
waiver coverage included), at cent precision, with no truncation, and no
gold. The system prompt carries the taxonomy ids, the severity of each id
and the allowed values of `line`, so a model is not asked to guess the
label vocabulary.

`PROMPT_VERSION` changes whenever a byte of the prompt or the payload
format changes; every recorded completion carries it and the sha256 of the
exact prompt it answered.
"""

from __future__ import annotations

import hashlib
import json

from plumb_forge.schema import Task
from plumb_forge.verify import _SEV

PROMPT_VERSION = "text-v1"

_TAXONOMY = [
    ("MATH_ERROR", "a schedule line where this_period != cumulative - "
     "prior_cumulative, or balance != contract - cumulative"),
    ("OVERPAYMENT", "a schedule line where cumulative > contract"),
    ("CO_EXCEEDED", "a change order whose applied amount > approved amount"),
    ("TOTAL_MISMATCH", "sum of line contract amounts != original contract "
     "sum, or sum of line cumulative != total completed + stored"),
    ("RETAINAGE_ERROR", "less retainage != total completed + stored x "
     "retainage rate"),
    ("PRIOR_PAYMENT_ERROR", "current payment due != completed + stored - "
     "less retainage - prior payments"),
    ("WAIVER_MISSING", "current payment due > waiver coverage"),
    ("DOUBLE_COUNT", "the same line description listed more than once"),
    ("PERCENT_OVERSTATED", "a schedule line with percent complete > 1.000"),
]


def system_prompt() -> str:
    sev = {t.value: s.value for t, s in _SEV.items()}
    rows = "\n".join(f"- {name} (severity {sev[name]}): {desc}"
                     for name, desc in _TAXONOMY)
    return (
        "You are a construction pay-application reviewer. Check the "
        "application below and report every exception you find.\n"
        "Exception types:\n" + rows + "\n"
        "Answer with one JSON object and nothing else:\n"
        '{"verdict": "PASS" or "FLAG", "exceptions": [{"type": <type id>, '
        '"severity": "HIGH"|"MEDIUM"|"LOW", "line": <where>}]}\n'
        '"line" is the schedule line description for a line-level '
        'exception; "G702 (1)" or "G702 (2)" for TOTAL_MISMATCH (contract '
        'sum, completed + stored); "G702 (4)" for RETAINAGE_ERROR; '
        '"G702 (8)" for PRIOR_PAYMENT_ERROR; "CO <number>" for CO_EXCEEDED; '
        '"waivers" for WAIVER_MISSING.\n'
        'If nothing is wrong answer {"verdict": "PASS", "exceptions": []}.'
    )


def _m(v: float) -> str:
    return f"{v:,.2f}"


def render_payload(task: Task) -> str:
    """Every oracle-relevant field, as text. Reads no gold."""
    p, c = task.payapp, task.context
    out = [
        "APPLICATION AND CERTIFICATION FOR PAYMENT (G702)",
        f"1. Original contract sum: {_m(c.contract_sum)}",
        f"2. Total completed + stored: {_m(p.completed_stored)}",
        f"Retainage rate: {c.retainage_pct:.4f}",
        f"4. Less retainage: {_m(p.less_retainage)}",
        f"6. Less prior payments: {_m(p.prior_payments)}",
        f"8. Current payment due: {_m(p.current_due)}",
        "",
        "SCHEDULE OF VALUES (G703)",
        "no | description | contract | percent_complete | prior_cumulative "
        "| this_period | cumulative | balance",
    ]
    for i, l in enumerate(p.lines, 1):
        prior = c.prior_cumulative.get(l.description)
        out.append(
            f"{i} | {l.description} | {_m(l.contract_amount)} | "
            f"{l.percent_complete:.3f} | "
            f"{'n/a' if prior is None else _m(prior)} | {_m(l.this_period)} "
            f"| {_m(l.cumulative)} | {_m(l.balance)}")
    out += ["", "CHANGE ORDERS"]
    if c.change_orders:
        out += [f"CO {co.number} | approved {_m(co.approved_amount)} | "
                f"applied {_m(co.applied_amount)}" for co in c.change_orders]
    else:
        out.append("none")
    out += ["", f"WAIVER COVERAGE: {_m(c.waiver_amount)}"]
    return "\n".join(out)


def messages(task: Task) -> list[dict]:
    return [{"role": "system", "content": system_prompt()},
            {"role": "user", "content": render_payload(task)}]


def prompt_sha256(msgs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(
        msgs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
