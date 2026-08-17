"""Model-output contract + parser for Payforge (camelCase)."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field


class ExceptionOut(BaseModel):
    type: str
    severity: str
    line: str = ""
    observed: str = ""
    corrected: str = ""
    citation: str = ""
    correction: str = ""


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

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse(raw: str) -> VerdictOut | None:
    if not raw:
        return None
    m = _JSON_RE.search(raw)
    if not m:
        return None
    try:
        return VerdictOut.model_validate(json.loads(m.group(0)))
    except Exception:
        return None
