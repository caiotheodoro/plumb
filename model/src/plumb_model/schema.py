"""Model-output contract + parser for Plumb (camelCase)."""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel, Field, field_validator

_log = logging.getLogger(__name__)


class ExceptionOut(BaseModel):
    type: str
    severity: str
    line: str = ""
    observed: str = ""
    corrected: str = ""
    citation: str = ""
    correction: str = ""

    @field_validator("line", "observed", "corrected", "citation", "correction",
                     mode="before")
    @classmethod
    def _coerce_str(cls, v):
        # Models frequently emit figures/line refs as numbers, not strings.
        if isinstance(v, (int, float)):
            return str(v)
        return v


class VerdictOut(BaseModel):
    verdict: str
    exceptions: list[ExceptionOut] = Field(default_factory=list)


SYSTEM_PROMPT = (
    "You are a construction pay-application QC reviewer. Given the G702/G703 "
    "documents, emit JSON {\"verdict\": \"PASS\"|\"FLAG\", \"exceptions\": "
    "[{type, severity, line, observed, corrected, citation, correction}]}. "
    "Recompute every line's arithmetic, retainage, change-order entitlements, "
    "and waivers. Emit only the JSON."
)

_VALID_VERDICTS = ("PASS", "FLAG")


def _scan_balanced(raw: str, start: int) -> int | None:
    """Return index of the `}` matching the `{` at `start`, or None."""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(raw)):
        c = raw[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _json_candidates(raw: str):
    """Yield balanced top-level JSON object substrings, best-effort."""
    i = 0
    while True:
        start = raw.find("{", i)
        if start < 0:
            return
        end = _scan_balanced(raw, start)
        if end is not None:
            yield raw[start : end + 1]
        i = start + 1


def parse(raw: str) -> VerdictOut | None:
    """Parse a model answer into a VerdictOut; None = parse miss."""
    if not raw:
        return None
    for text in _json_candidates(raw):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            _log.debug("JSON decode failed: %s", e)
            continue
        try:
            out = VerdictOut.model_validate(data)
        except Exception as e:
            _log.debug("validation failed: %s", e)
            continue
        if out.verdict not in _VALID_VERDICTS:
            _log.warning("invalid verdict %r", out.verdict)
            continue
        return out
    _log.info("parse miss on %d-char output", len(raw) if raw else 0)
    return None
