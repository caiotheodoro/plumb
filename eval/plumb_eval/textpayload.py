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
    for i, ln in enumerate(p.lines, 1):
        prior = c.prior_cumulative.get(ln.description)
        out.append(
            f"{i} | {ln.description} | {_m(ln.contract_amount)} | "
            f"{ln.percent_complete:.3f} | "
            f"{'n/a' if prior is None else _m(prior)} | {_m(ln.this_period)} "
            f"| {_m(ln.cumulative)} | {_m(ln.balance)}")
    out += ["", "CHANGE ORDERS"]
    if c.change_orders:
        out += [f"CO {co.number} | approved {_m(co.approved_amount)} | "
                f"applied {_m(co.applied_amount)}" for co in c.change_orders]
    else:
        out.append("none")
    out += ["", f"WAIVER COVERAGE: {_m(c.waiver_amount)}"]
    return "\n".join(out)


# docs/DECISIONS.md R15: a second system prompt, for the prompt-sensitivity
# pilot. Same payload, same output format, same taxonomy ids, severities and
# `line` vocabulary as text-v1. What differs: the nine rules are written as
# numbered checks that name the printed fields to compare, the reviewer is
# told to report a check only when this form's figures fail it, and that a
# one-cent difference counts. It was written before any seed-777 completion
# under it existed and is never edited; a change is a new version.
PROMPT_VERSION_2 = "text-v2"
PROMPT_VERSIONS = (PROMPT_VERSION, PROMPT_VERSION_2)

_CHECKS = [
    ("MATH_ERROR", "on every schedule line, this_period must equal "
     "cumulative minus prior_cumulative, and balance must equal contract "
     "minus cumulative"),
    ("OVERPAYMENT", "on every schedule line, cumulative must not be "
     "greater than contract"),
    ("CO_EXCEEDED", "for every change order, the applied amount must not "
     "be greater than the approved amount"),
    ("TOTAL_MISMATCH", "the contract column must add up to line 1 "
     "(original contract sum), and the cumulative column must add up to "
     "line 2 (total completed + stored)"),
    ("RETAINAGE_ERROR", "line 4 (less retainage) must equal line 2 times "
     "the retainage rate, rounded to the cent"),
    ("PRIOR_PAYMENT_ERROR", "line 8 (current payment due) must equal "
     "line 2 minus line 4 minus line 6"),
    ("WAIVER_MISSING", "the waiver coverage must not be less than line 8 "
     "(current payment due)"),
    ("DOUBLE_COUNT", "no line description may appear on more than one "
     "schedule line"),
    ("PERCENT_OVERSTATED", "on every schedule line, percent_complete must "
     "not be greater than 1.000"),
]


def system_prompt_v2() -> str:
    sev = {t.value: s.value for t, s in _SEV.items()}
    rows = "\n".join(
        f"{i}. {name} (severity {sev[name]}): {desc}."
        for i, (name, desc) in enumerate(_CHECKS, 1))
    return (
        "You audit one construction pay application: a G702 summary, a "
        "G703 schedule of values, the change orders and the lien-waiver "
        "coverage. Run the nine checks below, in order, on the figures "
        "printed in the application. Report a check only if the figures of "
        "this application fail it. An application can fail no check, one "
        "check or several; do not report a check it passes. Amounts are in "
        "dollars and cents, and a difference of one cent is a failure.\n"
        "Checks:\n" + rows + "\n"
        "Answer with one JSON object and nothing else, no explanation:\n"
        '{"verdict": "PASS" or "FLAG", "exceptions": [{"type": <check '
        'name>, "severity": "HIGH"|"MEDIUM"|"LOW", "line": <where>}]}\n'
        '"line" is the schedule line description for MATH_ERROR, '
        'OVERPAYMENT, DOUBLE_COUNT and PERCENT_OVERSTATED; "G702 (1)" or '
        '"G702 (2)" for TOTAL_MISMATCH (contract sum, completed + stored); '
        '"G702 (4)" for RETAINAGE_ERROR; "G702 (8)" for '
        'PRIOR_PAYMENT_ERROR; "CO <number>" for CO_EXCEEDED; "waivers" for '
        "WAIVER_MISSING.\n"
        'If every check passes answer {"verdict": "PASS", "exceptions": []}.'
    )


_SYSTEM = {PROMPT_VERSION: system_prompt, PROMPT_VERSION_2: system_prompt_v2}


def messages(task: Task, prompt_version: str = PROMPT_VERSION) -> list[dict]:
    if prompt_version not in _SYSTEM:
        raise ValueError(f"unknown prompt version {prompt_version!r}; "
                         f"known: {PROMPT_VERSIONS}")
    return [{"role": "system", "content": _SYSTEM[prompt_version]()},
            {"role": "user", "content": render_payload(task)}]


def prompt_sha256(msgs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(
        msgs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
