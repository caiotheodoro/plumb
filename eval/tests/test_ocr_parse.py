"""Arm A3 Tesseract parser tests (issue #23, R40).

These tests hard-require the tesseract binary: they are the round-trip
evidence for the parser harness, and skipping them silently would fabricate
a passing harness. CI installs tesseract-ocr for the eval test job.
"""

import inspect

import pytest
from plumb_forge.generate import WORK, WORK_V07, benchmark_tasks, render_app

from plumb_eval.ocr_parse import (
    TESSERACT_PSM,
    TesseractUnavailable,
    _edit_distance,
    _snap_work,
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


def _radius2_collision_pairs(vocab: list[str]) -> set[frozenset[str]]:
    # If two vocabulary strings are edit distance <=4 apart, some intermediate
    # string can be within radius 2 of both. That is a possible collision zone,
    # not a claim that Tesseract emitted it for any benchmark row.
    return {
        frozenset((a, b))
        for i, a in enumerate(vocab)
        for b in vocab[i + 1:]
        if _edit_distance(a, b) <= 4
    }


def test_tesseract_psm_is_fixed_single_column_layout():
    # The form is one printed column. PSM 6's uniform-block prior was the
    # host-unstable harness defect: Tesseract 5.5.0 hallucinated an interior
    # zero into fixed-width percent 1.050 on clean scans. The exact mode is
    # pinned so a well-meaning "simpler" OCR invocation cannot silently
    # reintroduce that engine-dependent parse-miss class.
    assert TESSERACT_PSM == "4"


def test_trade_vocabulary_union_adds_no_radius2_collision():
    union = list(dict.fromkeys(WORK + WORK_V07))
    assert len(union) == len(WORK) + 1
    assert _edit_distance("Speculaing", "Specialties") == 5
    # The twin pair is outside both radius-2 neighborhoods: by the triangle
    # inequality, no OCR string within two edits of one twin can also be within
    # two edits of the other. Cross-twin acceptance would require at least
    # three OCR edits from the printed text, outside the correction radius.
    assert _snap_work("Speculaing") == "Speculaing"
    assert _snap_work("Specialties") == "Specialties"

    # The broader historical vocabulary is not collision-free at radius 2.
    # These overlaps predate the union; adding WORK_V07's one distinct string
    # must add no further pair. The exact set is pinned so a future vocabulary
    # edit cannot silently widen the ambiguous OCR surface.
    historical = _radius2_collision_pairs(WORK)
    assert historical == {
        frozenset(("Sitework", "Millwork")),
        frozenset(("HVAC", "Tile")),
        frozenset(("Paint", "Tile")),
    }
    assert _radius2_collision_pairs(union) == historical
    assert min(_edit_distance("Specialties", w) for w in WORK) == 5

    # Exact canonical strings in the historical collision pairs still snap to
    # themselves: their mate is outside radius 2 when the OCR text is exact.
    assert _snap_work("Sitework") == "Sitework"
    assert _snap_work("Millwork") == "Millwork"
    assert _snap_work("HVAC") == "HVAC"
    assert _snap_work("Tile") == "Tile"

    # Constructed interior points in pre-existing collision zones fail closed.
    # TiAC is equidistant; Milework is nearer Millwork than Sitework but still
    # within radius 2 of both, so nearest-distance order would be a guess.
    assert _edit_distance("TiAC", "HVAC") == 2
    assert _edit_distance("TiAC", "Tile") == 2
    assert _snap_work("TiAC") is None
    assert _edit_distance("Milework", "Sitework") == 2
    assert _edit_distance("Milework", "Millwork") == 1
    assert _snap_work("Milework") is None


def test_v05_v07_twin_trade_scans_round_trip_and_miss_controls():
    v05 = benchmark_tasks(777, 12, 303, cue_seed=404, cue_version="0.5")[11]
    v07 = benchmark_tasks(777, 12, 303, cue_seed=404, cue_version="0.7")[11]
    assert v05.task_id == v07.task_id == "pay-777-217913792"
    assert v05.context.difficulty == v07.context.difficulty == 0.07
    assert "Speculaing" in [line.description for line in v05.payapp.lines]
    assert "Specialties" in [line.description for line in v07.payapp.lines]

    for task, trade in ((v05, "Speculaing"), (v07, "Specialties")):
        png = render_app(task.payapp, task.context)
        lines = ocr_lines(png)
        assert sum(trade in line for line in lines) == 1
        got = parse(lines, None)
        assert got is not None
        for field in ("completed_stored", "less_retainage", "prior_payments", "current_due"):
            assert _close(getattr(got, field), getattr(task.payapp, field))
        assert len(got.lines) == len(task.payapp.lines)
        for gl, gold in zip(got.lines, task.payapp.lines, strict=True):
            assert gl.description == gold.description
            for field in ("contract_amount", "percent_complete", "this_period", "cumulative", "balance"):
                assert _close(getattr(gl, field), getattr(gold, field))

        # Negative control on the real Tesseract line layout: replacing the
        # trade with an unmatched description is still a parse miss, not a
        # nearest-vocabulary guess or a partially accepted row.
        mutated = [line.replace(trade, "Zebra Quilting", 1) if trade in line else line
                   for line in lines]
        assert parse(mutated, None) is None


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
