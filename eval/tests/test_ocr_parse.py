from __future__ import annotations

import inspect
import random
import shutil

import pytest

from plumb_forge.generate import render_app, task
from plumb_forge.schema import ExceptionType
from plumb_eval.ocr_parse import ocr_lines, parse, parse_png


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


def test_parser_reads_no_gold():
    sig = inspect.signature(parse)
    assert list(sig.parameters) == ["lines", "ctx"]
    sig_png = inspect.signature(parse_png)
    assert list(sig_png.parameters) == ["png", "ctx"]
    assert "task" not in sig.parameters and "gold" not in sig.parameters


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract is not installed on this host")
def test_clean_render_round_trips_through_tesseract():
    # Low-difficulty forms are unrotated/unblurred by the frozen renderer.
    checked = 0
    for seed in range(100, 160):
        t = task(random.Random(seed), seed=seed, n_exceptions=1, difficulty=0.1,
                 injections=[ExceptionType.MATH_ERROR])
        png = render_app(t.payapp, t.context)
        got = parse(ocr_lines(png), t.context)
        if got is not None:
            assert got.model_dump(mode="json") == t.payapp.model_dump(mode="json")
            checked += 1
        if checked >= 5:
            break
    assert checked >= 5
