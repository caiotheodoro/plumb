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


def test_tesseract_invocation_is_observed_exactly(monkeypatch):
    # R43 closes R42's constant-only pin bypass: the real argv passed to
    # subprocess.run is captured and asserted, so mutating the invocation
    # away from the pinned segmentation mode fails the suite regardless of
    # what TESSERACT_PSM says.
    import plumb_eval.ocr_parse as oc
    captured = []

    def fake_run(argv, **kwargs):
        captured.append(list(argv))
        class P:
            returncode = 0
            stderr = b""
            stdout = (b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num"
                      b"\tleft\ttop\twidth\theight\tconf\ttext\n")
        return P()

    monkeypatch.setattr(oc.subprocess, "run", fake_run)
    # Exercise argv construction through _tesseract_tsv's subprocess call
    # with a minimal valid PNG.
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("L", (8, 8), 255).save(buf, format="PNG")
    oc._tesseract_tsv(buf.getvalue(), 3)
    assert captured, "no tesseract invocation captured"
    argv = captured[0]
    i = argv.index("--psm")
    assert argv[i + 1] == TESSERACT_PSM == "4"
    assert argv[-1] == "tsv"
    assert argv[1:3] == ["stdin", "stdout"]


def test_fragmentation_fixtures_reconstruct_measured_phantom_splits():
    # Synthetic word boxes reproducing the phantom-split patterns measured
    # on clean scans (audit round 86): comma splits, mid-digit splits, and
    # overlapping boxes. Every digit in the output is a digit Tesseract
    # read; geometry decides only grouping.
    from plumb_eval.ocr_parse import rebuild_line

    def w(left, right, text):
        return (left, right, text)

    # Overlapping boxes (negative gap): '1,408,704.' + '13'.
    words = [w(20, 60, "Sitework"), w(100, 160, "1,408,704."), w(155, 163, "13")]
    assert rebuild_line(words) == "Sitework 1,408,704.13"
    # Mid-digit comma split, gap 3.3px: '395,65' + '1.42'.
    words = [w(100, 140, "395,65"), w(143.3, 160, "1.42")]
    assert rebuild_line(words) == "395,651.42"
    # Comma split, gap 2px: '339,' + '463.21'.
    words = [w(100, 130, "339,"), w(132, 160, "463.21")]
    assert rebuild_line(words) == "339,463.21"
    # Chained split across three fragments.
    words = [w(100, 120, "1,"), w(121, 140, "160,"), w(143, 170, "769.99")]
    assert rebuild_line(words) == "1,160,769.99"
    # Real column boundary (gap >= 6px) is never merged.
    words = [w(100, 140, "12,000.00"), w(147, 165, "0.500")]
    assert rebuild_line(words) == "12,000.00 0.500"
    # Description words are never geometry-merged.
    words = [w(20, 40, "Structural"), w(41, 60, "Steel"), w(100, 140, "12,000.00")]
    assert rebuild_line(words) == "Structural Steel 12,000.00"


def test_margin_band_gap_is_ambiguous_parse_miss():
    # A numeric-numeric gap strictly inside (5.0, 6.0) can be neither a
    # confirmed phantom split nor a confirmed column boundary: the line
    # fails closed rather than guessing the grouping.
    from plumb_eval.ocr_parse import rebuild_line
    words = [(100.0, 140.0, "395,65"), (145.5, 165.0, "1.42")]
    assert rebuild_line(words) is None
    # Exactly at the structural column minimum is a real boundary.
    words = [(100.0, 140.0, "395,65"), (146.0, 166.0, "1.42")]
    assert rebuild_line(words) == "395,65 1.42"


def test_multipass_disagreement_is_parse_miss(monkeypatch):
    # Disagreement injection: if the two independent OCR passes produce any
    # different value, the scan is a parse miss, never a silent wrong value.
    import plumb_eval.ocr_parse as oc
    good = [
        "2. Total completed + stored: 6,000.00",
        "4. Less retainage: 0.00",
        "6. Less prior payments: 0.00",
        "8. Current payment due: 6,000.00",
        "SCHEDULE OF VALUES (G703)",
        "Sitework 12,000.00 0.500 6,000.00 6,000.00 6,000.00",
    ]
    mutated = [line.replace("6,000.00", "6,001.00", 1) if line.startswith("2.")
               else line for line in good]

    def fake_ocr(png, upscale=3, psm="4"):
        return good if psm == "4" else mutated

    monkeypatch.setattr(oc, "ocr_lines", fake_ocr)
    assert oc.payapp_from_scan(b"png", None) is None

    # Agreement across passes is accepted.
    monkeypatch.setattr(oc, "ocr_lines", lambda png, upscale=3, psm="4": list(good))
    got = oc.payapp_from_scan(b"png", None)
    assert got is not None
    assert _close(got.completed_stored, 6000.00)

    # A single-pass miss is a scan-level miss even if the other pass parses.
    def one_miss(png, upscale=3, psm="4"):
        return good if psm == "4" else ["garbage"]

    monkeypatch.setattr(oc, "ocr_lines", one_miss)
    assert oc.payapp_from_scan(b"png", None) is None


def test_parse_provenance_records_host_dependent_harness():
    from plumb_eval.ocr_parse import parse_provenance
    prov = parse_provenance()
    assert "tesseract" in prov["tesseract_version"].lower()
    assert prov["psm"] == "4"
    assert prov["ocr_configs"] == [[3, "4"], [3, "3"]]
    assert prov["fragment_merge_tau"] == 5.0
    assert prov["column_gap_min"] == 6.0
    assert prov["platform"]


def test_single_value_summary_line_band_gap_is_not_ambiguous():
    # R45: numbered G702/contract-sum lines carry exactly one money value
    # after the label colon, so no column boundary can exist in their
    # numeric tail. The 5.33px/5.67px phantom-split gaps measured in these
    # lines under Tesseract 5.5.0 are segmentation artifacts, not
    # ambiguity, and digit extraction concatenates the tail regardless.
    from plumb_eval.ocr_parse import rebuild_line
    words = [(20.0, 30.0, "6."), (34.0, 60.0, "Less"), (64.0, 90.0, "prior"),
             (94.0, 130.0, "payments:"), (134.0, 174.0, "395,65"),
             (179.33, 200.0, "1.42")]
    assert rebuild_line(words) == "6. Less prior payments: 395,651.42"
    # Row-shaped lines with the same gap still fail closed.
    row = [(20.0, 60.0, "Millwork"), (100.0, 140.0, "395,65"),
           (145.33, 165.0, "1.42")]
    assert rebuild_line(row) is None
