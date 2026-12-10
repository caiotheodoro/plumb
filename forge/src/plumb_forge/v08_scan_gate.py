"""Comparator-first developmental scan-inversion gate for a v0.8 concept.

This module is deliberately not a benchmark generator or measurement harness.
It renders twelve explicit clean single-page fixtures: eight development/
selection fixtures retained for provenance and four disjoint held-out fixtures
for the terminal gate. The image-only line-local template/Decimal decoder for
the fixed manifold documented in ``docs/design/V08_SCAN_GATE.md`` receives PNG
bytes only.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAGE_WIDTH = 1320
PAGE_HEIGHT = 480
FONT_SIZES = (16, 20)
SECTION_ORDERS = ("summary-lines", "lines-summary")
LINE_PITCHES = {16: tuple(range(28, 34)), 20: tuple(range(34, 40))}
MARGIN_X_RANGE = (30, 64)
MARGIN_Y_RANGE = (24, 48)
SECTION_X_OFFSET_RANGE = (0, 24)
CHAR_PAD = 1
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,+-/%():_$#&=<>"
_NONSPACE = tuple(c for c in CHARSET if c != " ")
_FONT_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "v06" / "fonts"


@dataclass(frozen=True)
class SummaryRow:
    label: str
    amount: Decimal


@dataclass(frozen=True)
class LineRow:
    number: int
    description: str
    contract: Decimal
    previous: Decimal
    this_period: Decimal
    cumulative: Decimal
    balance: Decimal


Row = SummaryRow | LineRow


@dataclass(frozen=True)
class Section:
    title: str
    rows: tuple[Row, ...]


@dataclass(frozen=True)
class ScanDocument:
    sections: tuple[Section, ...]


@dataclass(frozen=True)
class GateLayout:
    section_order: str
    font_size: int
    ruled: bool
    margin_x: int
    margin_y: int
    line_pitch: int
    header_bold: bool
    summary_x_offset: int
    lines_x_offset: int
    summary_amount_col: int
    line_c_col: int
    line_p_col: int
    line_t_col: int
    line_u_col: int
    line_b_col: int


@dataclass(frozen=True)
class ScanFixture:
    name: str
    document: ScanDocument
    layout: GateLayout


@dataclass(frozen=True)
class DecodedPage:
    lines: tuple[str, ...]
    font_size: int
    line_pitch: int
    pitch_cost: int
    mean_template_score: float


def dec(text: str) -> Decimal:
    return Decimal(text)


def _document(summary: tuple[SummaryRow, ...], lines: tuple[LineRow, ...]) -> ScanDocument:
    return ScanDocument((Section("SUMMARY", summary), Section("LINE ITEMS", lines)))


def _summary_rows(data: str) -> tuple[SummaryRow, ...]:
    rows: list[SummaryRow] = []
    for item in data.split(";"):
        label, amount = item.rsplit("|", 1)
        rows.append(SummaryRow(label, dec(amount)))
    return tuple(rows)


def _line_rows(data: str) -> tuple[LineRow, ...]:
    rows: list[LineRow] = []
    for item in data.split(";"):
        number, description, contract, previous, this_period, cumulative, balance = item.split("|")
        rows.append(LineRow(int(number), description, dec(contract), dec(previous), dec(this_period), dec(cumulative), dec(balance)))
    return tuple(rows)


# Compact pipe/semicolon tables are explicit fixture text, compressed only to keep
# the implementation plus tests within the lane's 600-line cap.
_SUMMARY_A = "CONTRACT SUM|90000.00;COMPLETED STORED|45250.25;LESS RETAINAGE|2262.51;PRIOR PAYMENTS|20000.00;CURRENT DUE|22987.74"
_LINES_A = "1|Site prep|12000.00|1000.00|500.00|1500.00|10500.00;2|MEP rough-in|30000.00|5000.00|2500.00|7500.00|22500.00;3|Interiors|48000.00|14000.00|2500.00|16500.00|31500.00"
_SUMMARY_B = "CONTRACT SUM|64500.00;COMPLETED STORED|31875.50;LESS RETAINAGE|1593.78;PRIOR PAYMENTS|17250.00;CURRENT DUE|13031.72"
_LINES_B = "1|Low voltage|9500.00|500.00|750.00|1250.00|8250.00;2|Millwork|22500.00|8000.00|1500.00|9500.00|13000.00;3|Final clean|32500.00|9000.00|1000.00|10000.00|22500.00"
_SUMMARY_C = "CONTRACT SUM|125000.00;COMPLETED STORED|42000.00;LESS RETAINAGE|2100.00;CURRENT DUE|39900.00"
_LINES_C = "1|Demolition|18000.00|2000.00|1500.00|3500.00|14500.00;2|Concrete|26000.00|4000.00|3000.00|7000.00|19000.00;3|Framing|41000.00|10000.00|5000.00|15000.00|26000.00;4|Enclosure|40000.00|15000.00|6000.00|21000.00|19000.00"
_SUMMARY_D = "CONTRACT SUM|78250.00;COMPLETED STORED|26000.00;LESS RETAINAGE|1300.00;PRIOR PAYMENTS|10000.00;CURRENT DUE|14700.00"
_LINES_D = "1|Mobilization|8500.00|1000.00|500.00|1500.00|7000.00;2|Punch list|69750.00|19000.00|5500.00|24500.00|45250.00"

DOC_A = _document(_summary_rows(_SUMMARY_A), _line_rows(_LINES_A))
DOC_B = _document(_summary_rows(_SUMMARY_B), _line_rows(_LINES_B))
DOC_C = _document(_summary_rows(_SUMMARY_C), _line_rows(_LINES_C))
DOC_D = _document(_summary_rows(_SUMMARY_D), _line_rows(_LINES_D))


def _layout(order: str, size: int, ruled: bool, margin_x: int, margin_y: int, pitch: int,
            bold_header: bool, summary_x: int, lines_x: int, column_shift: int) -> GateLayout:
    return GateLayout(
        order, size, ruled, margin_x, margin_y, pitch, bold_header, summary_x, lines_x,
        20 + column_shift, 19 + column_shift, 31 + column_shift, 43 + column_shift, 55 + column_shift, 67 + column_shift,
    )


# f01-f08 are development/selection evidence only: their text was corrected after
# an initial failed development outcome, so their pass cannot be the terminal gate.
DEVELOPMENT_FIXTURES: tuple[ScanFixture, ...] = (
    ScanFixture("f01-summary-16-ruled-bold", DOC_A, _layout("summary-lines", 16, True, 36, 30, 28, True, 0, 8, 0)),
    ScanFixture("f02-lines-16-unruled-plain", DOC_A, _layout("lines-summary", 16, False, 44, 36, 30, False, 12, 2, 1)),
    ScanFixture("f03-summary-20-ruled-plain", DOC_A, _layout("summary-lines", 20, True, 50, 34, 34, False, 4, 16, 2)),
    ScanFixture("f04-lines-20-unruled-bold", DOC_A, _layout("lines-summary", 20, False, 40, 42, 36, True, 18, 6, 3)),
    ScanFixture("f05-summary-16-ruled-plain", DOC_B, _layout("summary-lines", 16, True, 58, 28, 32, False, 7, 15, 2)),
    ScanFixture("f06-lines-16-unruled-bold", DOC_B, _layout("lines-summary", 16, False, 34, 40, 29, True, 16, 0, 3)),
    ScanFixture("f07-summary-20-ruled-bold", DOC_B, _layout("summary-lines", 20, True, 48, 38, 38, True, 2, 10, 1)),
    ScanFixture("f08-lines-20-unruled-plain", DOC_B, _layout("lines-summary", 20, False, 56, 32, 35, False, 14, 4, 2)),
)

# h01-h04 are the disjoint held-out terminal fixtures. Their exact outcomes were
# not inspected before the decoder inherited unchanged from commit 8244062 was frozen.
HELDOUT_FIXTURES: tuple[ScanFixture, ...] = (
    ScanFixture("h01-summary-16-unruled-plain", DOC_C, _layout("summary-lines", 16, False, 30, 24, 31, False, 20, 24, 1)),
    ScanFixture("h02-lines-16-ruled-bold", DOC_D, _layout("lines-summary", 16, True, 64, 40, 33, True, 24, 20, 3)),
    ScanFixture("h03-summary-20-unruled-bold", DOC_C, _layout("summary-lines", 20, False, 62, 48, 37, True, 10, 22, 2)),
    ScanFixture("h04-lines-20-ruled-plain", DOC_D, _layout("lines-summary", 20, True, 32, 26, 39, False, 22, 12, 3)),
)

FIXTURES: tuple[ScanFixture, ...] = DEVELOPMENT_FIXTURES + HELDOUT_FIXTURES


@cache
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(str(_FONT_DIR / name), size)


@cache
def _spec(size: int) -> tuple[int, int]:
    font = _font(size, False)
    advance = max(font.getlength(c) for c in CHARSET if c != " ")
    pitch = int(math.ceil(advance)) + 2
    ascent, descent = font.getmetrics()
    return pitch, ascent + descent + 4


@cache
def _templates(size: int, bold: bool) -> tuple[dict[bytes, str], np.ndarray, np.ndarray]:
    pitch, height = _spec(size)
    exact: dict[bytes, str] = {}
    arrays = []
    for ch in _NONSPACE:
        img = Image.new("L", (pitch, height), 255)
        ImageDraw.Draw(img).text((CHAR_PAD, CHAR_PAD), ch, fill=0, font=_font(size, bold))
        arr = np.asarray(img) < 150
        key = arr.tobytes()
        if key in exact and exact[key] != ch:
            raise ValueError(f"ambiguous template at size {size}: {ch!r}/{exact[key]!r}")
        exact[key] = ch
        arrays.append(arr.astype(np.uint8).reshape(-1))
    mat = np.stack(arrays)
    return exact, mat, mat.sum(axis=1).astype(np.float64)


def _money(value: Decimal) -> str:
    return format(value, ".2f")


def _place_columns(parts: list[tuple[int, str]]) -> str:
    width = max(col + len(text) for col, text in parts)
    chars = [" "] * width
    for col, text in parts:
        for i, ch in enumerate(text):
            pos = col + i
            if chars[pos] != " ":
                raise ValueError(f"column overlap at {pos}")
            chars[pos] = ch
    return "".join(chars).rstrip()


def _row_text(row: Row, layout: GateLayout) -> str:
    if isinstance(row, SummaryRow):
        return _place_columns([(0, row.label), (layout.summary_amount_col, _money(row.amount))])
    return _place_columns([
        (0, f"L{row.number:02d}"),
        (4, row.description),
        (layout.line_c_col, "C " + _money(row.contract)),
        (layout.line_p_col, "P " + _money(row.previous)),
        (layout.line_t_col, "T " + _money(row.this_period)),
        (layout.line_u_col, "U " + _money(row.cumulative)),
        (layout.line_b_col, "B " + _money(row.balance)),
    ])


def _ordered_sections(document: ScanDocument, order: str) -> tuple[Section, ...]:
    by_title = {s.title: s for s in document.sections}
    titles = ("SUMMARY", "LINE ITEMS") if order == "summary-lines" else ("LINE ITEMS", "SUMMARY")
    return tuple(by_title[t] for t in titles)


def expected_document(fixture: ScanFixture) -> ScanDocument:
    """Structured expectation in visible section order; never given to the decoder."""
    return ScanDocument(_ordered_sections(fixture.document, fixture.layout.section_order))


def _display_rows(fixture: ScanFixture) -> list[tuple[str, int, bool]]:
    layout = fixture.layout
    out: list[tuple[str, int, bool]] = []
    for section in _ordered_sections(fixture.document, layout.section_order):
        xoff = layout.summary_x_offset if section.title == "SUMMARY" else layout.lines_x_offset
        out.append((section.title, xoff, True))
        out.extend((_row_text(row, layout), xoff, False) for row in section.rows)
    return out


def render_fixture(fixture: ScanFixture) -> bytes:
    """Render one explicit fixture deterministically as a grayscale PNG."""
    layout = fixture.layout
    rows = _display_rows(fixture)
    img = Image.new("L", (PAGE_WIDTH, PAGE_HEIGHT), 255)
    draw = ImageDraw.Draw(img)
    if layout.ruled:
        for i in range(len(rows) + 1):
            y = layout.margin_y + i * layout.line_pitch - 3
            draw.line((layout.margin_x, y, PAGE_WIDTH - layout.margin_x, y), fill=0, width=1)
    pitch, height = _spec(layout.font_size)
    for i, (text, xoff, is_header) in enumerate(rows):
        x0 = layout.margin_x + xoff
        y0 = layout.margin_y + i * layout.line_pitch
        if x0 + len(text) * pitch + CHAR_PAD >= PAGE_WIDTH or y0 + height >= PAGE_HEIGHT:
            raise ValueError(f"fixture {fixture.name} exceeds page bounds")
        bold = is_header and layout.header_bold
        for col, ch in enumerate(text):
            if ch not in CHARSET:
                raise ValueError(f"character outside declared manifold: {ch!r}")
            draw.text((x0 + CHAR_PAD + col * pitch, y0 + CHAR_PAD), ch, fill=0, font=_font(layout.font_size, bold))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False, compress_level=1)
    return buf.getvalue()


def raw_sha256(png: bytes) -> str:
    import hashlib

    img = Image.open(io.BytesIO(png)).convert("L")
    return hashlib.sha256(img.tobytes()).hexdigest()


def _mask_rules(binary: np.ndarray) -> np.ndarray:
    out = binary.copy()
    counts = out.sum(axis=1)
    out[counts > PAGE_WIDTH * 0.45, :] = False
    return out


def _line_bands(binary: np.ndarray) -> list[tuple[int, int]]:
    proj = binary.sum(axis=1)
    rows = np.flatnonzero(proj >= 2)
    if len(rows) == 0:
        return []
    bands = []
    start = prev = int(rows[0])
    for value in rows[1:]:
        row = int(value)
        if row > prev + 2:
            bands.append((start, prev))
            start = row
        prev = row
    bands.append((start, prev))
    return [(a, b) for a, b in bands if b - a >= 4 and proj[a:b + 1].sum() >= 5]


def _infer_line_pitch(bands: list[tuple[int, int]], size: int) -> tuple[int, int]:
    choices = LINE_PITCHES[size]
    if len(bands) < 2:
        return choices[0], 0
    tops = np.array([a for a, _ in bands], dtype=np.int64)
    diffs = np.diff(tops)
    costs = [int(np.abs(diffs - p).sum()) for p in choices]
    index = min(range(len(choices)), key=lambda i: (costs[i], choices[i]))
    return choices[index], costs[index]


def _crop_cells(binary: np.ndarray, x0: int, y0: int, ncols: int, size: int) -> list[np.ndarray]:
    pitch, height = _spec(size)
    cells = []
    for col in range(ncols):
        cell = np.zeros((height, pitch), dtype=bool)
        xa, xb = x0 + col * pitch, x0 + (col + 1) * pitch
        ya, yb = y0, y0 + height
        sx0, sy0 = max(0, xa), max(0, ya)
        sx1, sy1 = min(binary.shape[1], xb), min(binary.shape[0], yb)
        if sx0 < sx1 and sy0 < sy1:
            cell[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa] = binary[sy0:sy1, sx0:sx1]
        cells.append(cell)
    return cells


def _nearest(cell: np.ndarray, size: int, bold: bool) -> tuple[str, float]:
    exact, mat, template_ink = _templates(size, bold)
    key = cell.tobytes()
    if key in exact:
        return exact[key], 1.0
    flat = cell.astype(np.uint8).reshape(-1)
    ink = float(flat.sum())
    if ink == 0:
        return " ", 1.0
    inter = flat @ mat.T
    scores = 2.0 * inter / np.maximum(ink + template_ink, 1.0)
    index = int(scores.argmax())
    return _NONSPACE[index], float(scores[index])


def _exact_ratio(cells: list[np.ndarray], size: int, bold: bool) -> tuple[float, int]:
    exact, _, _ = _templates(size, bold)
    inked = 0
    matched = 0
    for cell in cells:
        if cell.any():
            inked += 1
            matched += int(cell.tobytes() in exact)
    return (matched / inked if inked else 0.0), inked


def _decode_band(binary: np.ndarray, band: tuple[int, int], size: int) -> tuple[str, float] | None:
    top, bottom = band
    xs = np.flatnonzero(binary[top:bottom + 1, :].sum(axis=0) > 0)
    if len(xs) == 0:
        return None
    minx, maxx = int(xs[0]), int(xs[-1])
    pitch, _ = _spec(size)
    best: tuple[float, int, int, int, bool] | None = None
    for bold in (False, True):
        for dx in range(0, 6):
            x0 = minx - dx
            for dy in range(2, 9):
                y0 = top - dy
                if x0 < 0 or y0 < 0:
                    continue
                ncols = max(1, (maxx - x0) // pitch + 1)
                ratio, inked = _exact_ratio(_crop_cells(binary, x0, y0, ncols, size), size, bold)
                candidate = (ratio, inked, x0, y0, bold)
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
    if best is None:
        return None
    _, _, x0, y0, bold = best
    ncols = max(1, (maxx - x0) // pitch + 1)
    chars = []
    qualities = []
    for cell in _crop_cells(binary, x0, y0, ncols, size):
        ch, quality = _nearest(cell, size, bold)
        chars.append(ch)
        if ch != " ":
            qualities.append(quality)
    score = sum(qualities) / len(qualities) if qualities else 0.0
    return "".join(chars).rstrip(), score


def decode_page(png: bytes) -> DecodedPage | None:
    """Decode text lines from PNG bytes only, within the public fixed manifold."""
    img = Image.open(io.BytesIO(png)).convert("L")
    if img.size != (PAGE_WIDTH, PAGE_HEIGHT):
        return None
    binary = _mask_rules(np.asarray(img) < 150)
    bands = _line_bands(binary)
    if not bands:
        return None
    candidates = []
    for size in FONT_SIZES:
        pitch, pitch_cost = _infer_line_pitch(bands, size)
        decoded = [_decode_band(binary, band, size) for band in bands]
        if any(x is None for x in decoded):
            continue
        lines_scores = [x for x in decoded if x is not None]
        mean = sum(score for _, score in lines_scores) / len(lines_scores)
        rank = mean - min(pitch_cost, 20) * 0.0001
        candidates.append((rank, size, pitch, pitch_cost, mean, tuple(text for text, _ in lines_scores)))
    if not candidates:
        return None
    _, size, pitch, pitch_cost, mean, lines = max(candidates, key=lambda x: x[0])
    return DecodedPage(lines=lines, font_size=size, line_pitch=pitch, pitch_cost=pitch_cost, mean_template_score=mean)


_SUMMARY_RE = re.compile(r"^([A-Z][A-Z0-9 /()_-]*?)\s+(-?\d+\.\d{2})$")
_LINE_RE = re.compile(
    r"^L(\d{2})\s+(.+?)\s+C\s+(-?\d+\.\d{2})\s+P\s+(-?\d+\.\d{2})\s+T\s+(-?\d+\.\d{2})\s+U\s+(-?\d+\.\d{2})\s+B\s+(-?\d+\.\d{2})$"
)


def parse_text_lines(lines: tuple[str, ...]) -> ScanDocument | None:
    """Parse decoded text into structured rows; malformed input is a miss."""
    sections: list[Section] = []
    title: str | None = None
    rows: list[Row] = []

    def close() -> bool:
        nonlocal rows, title
        if title is not None and rows:
            sections.append(Section(title, tuple(rows)))
            return True
        return False

    for text in lines:
        if text in ("SUMMARY", "LINE ITEMS"):
            if title is not None and not close():
                return None
            title = text
            rows = []
            continue
        if title == "SUMMARY":
            match = _SUMMARY_RE.fullmatch(text)
            if not match:
                return None
            rows.append(SummaryRow(match.group(1).strip(), Decimal(match.group(2))))
        elif title == "LINE ITEMS":
            match = _LINE_RE.fullmatch(text)
            if not match:
                return None
            rows.append(LineRow(
                int(match.group(1)), match.group(2).strip(), Decimal(match.group(3)), Decimal(match.group(4)),
                Decimal(match.group(5)), Decimal(match.group(6)), Decimal(match.group(7)),
            ))
        else:
            return None
    if title is not None and not close():
        return None
    if len(sections) != 2 or {s.title for s in sections} != {"SUMMARY", "LINE ITEMS"}:
        return None
    return ScanDocument(tuple(sections))


def decode_document(png: bytes) -> ScanDocument | None:
    """Image-only structured decode; the sole input is the PNG byte string."""
    page = decode_page(png)
    if page is None:
        return None
    return parse_text_lines(page.lines)


def fixture_roundtrip(fixture: ScanFixture) -> bool:
    """Gate boolean for one fixture; comparison happens outside the decoder."""
    return decode_document(render_fixture(fixture)) == expected_document(fixture)


def manifold_violations() -> list[str]:
    violations = []
    if len(FIXTURES) > 12:
        violations.append("fixture_count")
    for fixture in FIXTURES:
        layout = fixture.layout
        if layout.section_order not in SECTION_ORDERS:
            violations.append(f"{fixture.name}:order")
        if layout.font_size not in FONT_SIZES:
            violations.append(f"{fixture.name}:font_size")
        if layout.line_pitch not in LINE_PITCHES.get(layout.font_size, ()):
            violations.append(f"{fixture.name}:line_pitch")
        if not MARGIN_X_RANGE[0] <= layout.margin_x <= MARGIN_X_RANGE[1]:
            violations.append(f"{fixture.name}:margin_x")
        if not MARGIN_Y_RANGE[0] <= layout.margin_y <= MARGIN_Y_RANGE[1]:
            violations.append(f"{fixture.name}:margin_y")
        for value in (layout.summary_x_offset, layout.lines_x_offset):
            if not SECTION_X_OFFSET_RANGE[0] <= value <= SECTION_X_OFFSET_RANGE[1]:
                violations.append(f"{fixture.name}:section_x_offset")
    return violations
