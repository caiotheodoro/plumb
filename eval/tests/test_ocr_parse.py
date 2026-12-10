"""Arm A3 Tesseract parser tests (issue #23, R39).

These tests hard-require the tesseract binary: they are the round-trip
evidence for the parser harness, and skipping them silently would fabricate
a passing harness. CI installs tesseract-ocr for the eval test job.
"""

import inspect

import pytest
from plumb_forge.generate import benchmark_tasks, render_app

from plumb_eval.ocr_parse import (
    TesseractUnavailable,
    ocr_lines,
    parse,
    payapp_from_scan,
    tesseract_version,
)

_TOL = 0.005

# 30 tasks under difficulty 0.3: no rotation, blur, speckle or stamp
# (forge/src/plumb_forge/generate.py `_augment`), so the scan is the clean
# printed layout and a correct parser round-trips it exactly.
_TASKS = [t for t in benchmark_tasks(777, 400, 303, cue_seed=404)
          if t.context.difficulty < 0.3][:30]


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= _TOL


def test_tesseract_binary_present():
    # Fail closed, never skip: a green suite without the arm's engine would
    # be a harness that cannot run its arm.
    assert "tesseract" in tesseract_version().lower()


def test_clean_render_round_trips():
    assert len(_TASKS) == 30, "draw must yield 30 no-augmentation tasks"
    mismatches = []
    for t in _TASKS:
        png = render_app(t.payapp, t.context)
        got = payapp_from_scan(png, t.context)
        if got is None:
            mismatches.append((t.task_id, "parse-miss"))
            continue
        errs = []
        for field in ("completed_stored", "less_retainage",
                      "prior_payments", "current_due"):
            if not _close(getattr(got, field), getattr(t.payapp, field)):
                errs.append((field, getattr(got, field), getattr(t.payapp, field)))
        if len(got.lines) != len(t.payapp.lines):
            errs.append(("n_lines", len(got.lines), len(t.payapp.lines)))
        else:
            for gl, gold in zip(got.lines, t.payapp.lines, strict=True):
                if gl.description != gold.description:
                    errs.append(("description", gl.description, gold.description))
                for f in ("contract_amount", "percent_complete", "this_period",
                          "cumulative", "balance"):
                    if not _close(getattr(gl, f), getattr(gold, f)):
                        errs.append((gold.description, f, getattr(gl, f), getattr(gold, f)))
        if errs:
            mismatches.append((t.task_id, errs[:3]))
    assert not mismatches, f"round-trip failures: {mismatches[:4]}"


def test_parser_reads_no_gold():
    """The parser's input surface is PNG bytes and context only: no gold,
    no expected verdict, no task object."""
    sig = inspect.signature(payapp_from_scan)
    assert list(sig.parameters) == ["png", "ctx"]
    sig = inspect.signature(parse)
    assert list(sig.parameters) == ["lines", "ctx"]


def test_parse_miss_is_none_not_a_guess():
    # Garbage lines can never become a PayApplication: a parse miss is a
    # wrong verdict by contract, and inventing fields would fabricate skill.
    assert parse(["the quick brown fox"], None) is None
    assert parse([], None) is None


def test_ocr_lines_fail_closed_without_tesseract(monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda _exe: None)
    with pytest.raises(TesseractUnavailable):
        ocr_lines(b"\x89PNG")
    with pytest.raises(TesseractUnavailable):
        tesseract_version()


def test_unsnappable_description_is_parse_miss():
    # A row whose description is outside the public WORK vocabulary must
    # miss the parse, not snap to a wrong line item.
    line = "Zebra Quilting 12,000.00 0.500 6,000.00 6,000.00 6,000.00"
    assert parse([
        "2. Total completed + stored: 6,000.00",
        "4. Less retainage: 0.00",
        "6. Less prior payments: 0.00",
        "8. Current payment due: 6,000.00",
        "SCHEDULE OF VALUES (G703)",
        line,
    ], None) is None
