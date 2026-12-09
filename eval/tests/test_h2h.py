from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

from plumb_eval.h2h import (
    perfect_extraction_ceiling,
    validate_compact_rows,
    validate_freeze_payload,
    verdict_from_compact,
)
from plumb_forge.generate import task
from plumb_forge.schema import ExceptionType

ROOT = Path(__file__).resolve().parents[2]


def test_ceiling_is_one():
    t = task(random.Random(7), seed=7, n_exceptions=1,
             injections=[ExceptionType.MATH_ERROR])
    row = perfect_extraction_ceiling(t)
    assert row["verdict_accuracy"] == 1.0
    assert row["caught"] == row["total"]


def test_compact_row_schema_and_verdict_reconstruction():
    row = {
        "task_id": "fixture-1",
        "parsed": True,
        "oracle_exceptions": [["MATH_ERROR", "HIGH", "Electrical"]],
        "field_prf": {"f1": 1.0},
    }
    assert validate_compact_rows([row]) == []
    verdict = verdict_from_compact(row)
    assert verdict is not None
    assert verdict.exceptions[0].type is ExceptionType.MATH_ERROR
    row["oracle_exceptions"] = [["NOT_A_TYPE", "HIGH", "x"]]
    assert validate_compact_rows([row])


def test_h2h_cli_validates_fixture_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({
        "task_id": "fixture-1", "parsed": False, "oracle_exceptions": [], "field_prf": {}
    }) + "\n")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "scripts" / "h2h.py"), "validate-fixtures", "--rows", str(path)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "1 compact fixture rows valid" in proc.stdout


def test_h2h_real_modes_refuse_before_freeze_assets():
    for args in (["pilot"], ["freeze"], ["report"], ["report", "--check"]):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "eval" / "scripts" / "h2h.py"), *args],
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 2
        assert "REFUSED" in proc.stderr


def test_freeze_payload_schema_fails_closed_without_real_inputs():
    errors = validate_freeze_payload({"schema": "plumb.h2h_freeze/1"})
    assert any("base model revision" in e for e in errors)
    assert any("contamination" in e for e in errors)
    assert any("arms missing A2-pub" in e for e in errors)
