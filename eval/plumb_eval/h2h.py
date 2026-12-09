"""Fixture-level machinery for the registered image-track head-to-head.

No real H2H rows, pilot readings, freeze artifact, or measurement report are
produced in wave 1.  These functions define schemas and refusal behaviour so
implementation details are testable before the external/AWS dependencies
exist.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from plumb_forge.schema import ExceptionType, Exception_, Verdict
from plumb_forge.score import score_predictions, verdict_correct
from plumb_forge.verify import verify
from plumb_forge.version import task_rounding

COMPACT_ROW_REQUIRED = {"task_id", "parsed", "oracle_exceptions", "field_prf"}
FREEZE_REQUIRED = {
    "schema",
    "arms",
    "train_file_sha256",
    "contamination",
    "n",
    "hypotheses",
    "holm_family",
    "decision_rule",
    "negative_sentence",
    "code_commit",
    "code_tree_sha256",
    "tesseract",
    "base_model",
}
HYPOTHESES = {"H1": "A2 minus A1", "H2": "A2 minus binding floor", "H3": "A2 minus A3"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_compact_row(row: dict[str, Any]) -> list[str]:
    errors = []
    missing = COMPACT_ROW_REQUIRED - set(row)
    if missing:
        errors.append(f"missing {sorted(missing)}")
        return errors
    if not isinstance(row["task_id"], str) or not row["task_id"]:
        errors.append("task_id must be non-empty")
    if not isinstance(row["parsed"], bool):
        errors.append("parsed must be boolean")
    if not isinstance(row["oracle_exceptions"], list):
        errors.append("oracle_exceptions must be a list")
    else:
        for exc in row["oracle_exceptions"]:
            if not (isinstance(exc, list) and len(exc) == 3):
                errors.append("oracle_exceptions entries must be [type,severity,line]")
                break
            try:
                ExceptionType(exc[0])
            except ValueError:
                errors.append(f"unknown exception type {exc[0]!r}")
                break
    if not isinstance(row["field_prf"], dict):
        errors.append("field_prf must be an object")
    return errors


def validate_compact_rows(rows: list[dict[str, Any]]) -> list[str]:
    errors = []
    seen = set()
    for i, row in enumerate(rows):
        errors.extend(f"rows[{i}]: {e}" for e in validate_compact_row(row))
        if isinstance(row, dict) and row.get("task_id") in seen:
            errors.append(f"rows[{i}]: duplicate task_id")
        if isinstance(row, dict):
            seen.add(row.get("task_id"))
    return errors


def verdict_from_compact(row: dict[str, Any]) -> Verdict | None:
    if not row["parsed"]:
        return None
    exceptions = [
        Exception_(type=ExceptionType(t), severity=s, line=line, observed="", corrected="", citation="", correction="")
        for t, s, line in row["oracle_exceptions"]
    ]
    return Verdict(verdict="FLAG" if exceptions else "PASS", exceptions=exceptions)


def perfect_extraction_ceiling(task) -> dict:
    """Pipeline test: exact printed fields through the oracle must score 1."""
    verdict = verify(task.payapp, task.context, task_rounding(task))
    row = score_predictions(task.expected, verdict)
    row["verdict_accuracy"] = float(verdict_correct(row))
    return row


def validate_freeze_payload(payload: dict[str, Any]) -> list[str]:
    errors = []
    missing = FREEZE_REQUIRED - set(payload)
    if missing:
        errors.append(f"missing {sorted(missing)}")
    if payload.get("schema") != "plumb.h2h_freeze/1":
        errors.append("schema must be plumb.h2h_freeze/1")
    arms = payload.get("arms", {})
    for arm in ("A1", "A2", "A2-pub", "A3"):
        if arm not in arms:
            errors.append(f"arms missing {arm}")
    if set(payload.get("hypotheses", {})) != set(HYPOTHESES):
        errors.append("hypotheses must be exactly H1,H2,H3")
    contamination = payload.get("contamination", {})
    if contamination.get("exact") != 0 or contamination.get("near_duplicate") != 0:
        errors.append("contamination gate is not zero")
    if not payload.get("base_model", {}).get("revision"):
        errors.append("base model revision is unpinned")
    if not payload.get("tesseract", {}).get("version"):
        errors.append("tesseract version is unrecorded")
    return errors


def blocked_reason() -> str:
    return (
        "H2H execution is blocked: v0.7 held-out files do not exist, #7 adapter/recipe "
        "recovery is unavailable, AWS/GPU and external model weights are unauthorized, "
        "and no h2h-freeze tag has been pushed"
    )
