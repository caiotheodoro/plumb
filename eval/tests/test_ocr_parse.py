from __future__ import annotations

import inspect
import io
import random
import shutil

import pytest
from PIL import Image

from plumb_forge.generate import render_app, task
from plumb_forge.schema import ExceptionType
from plumb_eval.ocr_parse import _ocr_input, ocr_lines, parse, parse_png


def _printed_lines(t):
    lines = [
        f"2. Total completed + stored: {t.payapp.completed_stored:,.2f}",
        f"4. Less retainage: {t.payapp.less_retainage:,.2f}",
        f"6. Less prior payments: {t.payapp.prior_payments:,.2f}",
        f"8. Current payment due: {t.payapp.current_due:,.2f}",
        "SCHEDULE OF VALUES (G703)",
    ]
    for line in t.payapp.lines:
        lines.append(
            f"{line.description:22s} {line.contract_amount:>14,.2f} "
            f"{line.percent_complete:6.3f} {line.this_period:>14,.2f} "
            f"{line.cumulative:>14,.2f} {line.balance:>14,.2f}"
        )
    return lines


def test_parse_fixed_layout_round_trips_without_ocr():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    got = parse(_printed_lines(t), t.context)
    assert got is not None
    assert got.model_dump(mode="json") == t.payapp.model_dump(mode="json")


def test_parse_miss_on_unknown_description_is_not_repaired():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    lines = _printed_lines(t)
    parts = lines[-1].split()
    parts[0] = "Not-A-Public-Work-Description"
    lines[-1] = " ".join(parts)
    assert parse(lines, t.context) is None


def test_ocr_input_is_deterministic_and_gold_blind_preprocessing():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    png = render_app(t.payapp, t.context)
    first = _ocr_input(png)
    assert first == _ocr_input(png)
    assert Image.open(io.BytesIO(first)).size == (1520, 1800)


def test_parser_reads_no_gold():
    sig = inspect.signature(parse)
    assert list(sig.parameters) == ["lines", "ctx"]
    sig_png = inspect.signature(parse_png)
    assert list(sig_png.parameters) == ["png", "ctx"]
    assert "task" not in sig.parameters and "gold" not in sig.parameters


def _payapp_errors(got, want, tol: float = 0.005) -> list[str]:
    errors = []
    for field in ("completed_stored", "less_retainage", "prior_payments", "current_due"):
        if abs(getattr(got, field) - getattr(want, field)) > tol:
            errors.append(f"{field}: got {getattr(got, field)} want {getattr(want, field)}")
    if len(got.lines) != len(want.lines):
        errors.append(f"line count: got {len(got.lines)} want {len(want.lines)}")
        return errors
    for i, (gline, wline) in enumerate(zip(got.lines, want.lines, strict=True)):
        if gline.description != wline.description:
            errors.append(f"line {i} description: got {gline.description!r} want {wline.description!r}")
        for field in ("contract_amount", "percent_complete", "this_period", "cumulative", "balance"):
            if abs(getattr(gline, field) - getattr(wline, field)) > tol:
                errors.append(
                    f"line {i} {field}: got {getattr(gline, field)} want {getattr(wline, field)}"
                )
    return errors


def test_clean_render_round_trips():
    """Acceptance: exactly 30 difficulty<0.3 clean renders round-trip.

    Tesseract is part of the A3 comparator, not an optional local extra.  Its
    absence must fail this test rather than silently reduce the acceptance
    evidence; CI installs the distro package before the eval pytest job.
    """
    if shutil.which("tesseract") is None:
        pytest.fail("tesseract is required for the 30-task OCR acceptance test")
    tasks = []
    for i, seed in enumerate(range(100, 130)):
        difficulty = round((i % 30) / 100, 2)  # 0.00..0.29: no augmentation
        t = task(random.Random(seed), seed=seed, n_exceptions=1, difficulty=difficulty,
                 injections=[ExceptionType.MATH_ERROR])
        assert t.difficulty < 0.3
        tasks.append(t)
    assert len(tasks) == 30

    failures = []
    for t in tasks:
        png = render_app(t.payapp, t.context)
        got = parse(ocr_lines(png), t.context)
        if got is None:
            failures.append(f"{t.task_id}: parse miss")
            continue
        errors = _payapp_errors(got, t.payapp)
        if errors:
            failures.append(f"{t.task_id}: " + "; ".join(errors[:4]))
    assert not failures, "\n".join(failures)
