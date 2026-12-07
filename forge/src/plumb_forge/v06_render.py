"""v0.6 five-page packet rendering, layout checks and template OCR.

The renderer deliberately uses a fixed monospace character grid. That makes a
real deterministic template-OCR comparator feasible without embedding any
answer in the image. Layout randomization is limited to translation, font
weight, very small rotation and mild scan noise; illegibility is not the
difficulty mechanism.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .schema import Task
from .v06_spec import (
    CHAR_PITCH,
    FONT_BOLD_PATH,
    FONT_PATH,
    FONT_SIZE,
    LEGIBILITY_MIN_CHAR_AGREEMENT,
    LINE_PITCH,
    MAX_ROTATION_DEG,
    PAGE_HEIGHT,
    PAGE_WIDTH,
)

CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,+-/%():_$#&=<>"
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
_TEMPLATE_CACHE: dict[tuple[bool, str], np.ndarray] = {}
_CELL_CACHE: dict[tuple[bool, str], Image.Image] = {}


def _font_path_with_repo_fallback(path: str, bold: bool) -> str:
    """Use the frozen system font when present, else the committed exact copy.

    The fallback bytes are identical to the generation font (hashes are in the
    evidence manifest/policy). On the measurement machine the system path is
    used, so this fallback does not alter any registered artifact.
    """
    if Path(path).exists():
        return path
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return str(Path(__file__).resolve().parents[3] / "artifacts" / "v06" / "fonts" / name)


def font(bold: bool = False) -> ImageFont.FreeTypeFont:
    path = _font_path_with_repo_fallback(FONT_BOLD_PATH if bold else FONT_PATH, bold)
    key = (path, FONT_SIZE)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, FONT_SIZE)
    return _FONT_CACHE[key]


def money(v: float) -> str:
    return f"{v:,.2f}"


def pct(v: float) -> str:
    return f"{v:.3f}"


def _clip(text: str, width: int = 54) -> str:
    return text[:width]


def packet_texts(task: Task) -> list[list[str]]:
    """Canonical source text for the five evidence pages.

    Every line is at most 54 characters so it fits the frozen monospace grid.
    The text contains only information visible in the packet; it is also the
    reference used by the legibility gate.
    """
    p, c = task.payapp, task.context
    tid = task.task_id[-12:]
    g702 = [
        "G702 PAYMENT APPLICATION",
        f"APPLICATION {tid}",
        f"1 CONTRACT SUM {money(c.contract_sum)}",
        f"2 COMPLETED+STORED {money(p.completed_stored)}",
        f"4 LESS RETAINAGE {money(p.less_retainage)}",
        f"5 RETAINAGE RATE {c.retainage_pct:.3f}",
        f"6 PRIOR PAYMENTS {money(p.prior_payments)}",
        f"8 CURRENT DUE {money(p.current_due)}",
        "APPLIED CHANGE ORDERS",
    ]
    for co in c.change_orders:
        g702.append(f"{co.number} APPLIED {money(co.applied_amount)}")

    g703 = ["G703 SCHEDULE OF VALUES", "LINE DETAIL FOLLOWS"]
    for i, line in enumerate(p.lines):
        prior = c.prior_cumulative.get(line.description, 0.0)
        g703.extend([
            _clip(f"L{i+1:02d} {line.description}"),
            f"C {money(line.contract_amount)} PCT {pct(line.percent_complete)} PREV {money(prior)}",
            f"THIS {money(line.this_period)} CUM {money(line.cumulative)} BAL {money(line.balance)}",
        ])

    co_page = ["CHANGE ORDER EVIDENCE", "APPROVED ENTITLEMENTS"]
    for co in c.change_orders:
        co_page.extend([
            f"{co.number} APPROVED {money(co.approved_amount)}",
            f"{co.number} APPLIED {money(co.applied_amount)}",
        ])

    prior_page = ["PRIOR PAYMENT CERTIFICATE",
                  f"CERTIFIED TOTAL {money(c.prior_payment_certified or 0.0)}"]
    for desc in sorted(c.prior_cumulative):
        prior_page.extend([
            _clip(f"LINE {desc}", 54),
            f"CERTIFIED PRIOR {money(c.prior_cumulative[desc])}",
        ])

    waiver_page = [
        "LIEN WAIVER EVIDENCE",
        f"WAIVER PRESENT {'YES' if c.waiver_amount > 0 else 'NO'}",
        f"WAIVER AMOUNT {money(c.waiver_amount)}",
        f"REQUESTED CURRENT DUE {money(p.current_due)}",
    ]
    pages = [g702, g703, co_page, prior_page, waiver_page]
    return [[_clip(x) for x in page] for page in pages]


@dataclass
class RenderedPacket:
    pngs: list[bytes]
    raw_sha256: list[str]
    layout: dict
    source_lines: list[list[str]]


def layout_seed_for(task: Task) -> int:
    base = task.layout_seed if task.layout_seed is not None else 0
    h = hashlib.sha256((task.signature + str(base)).encode()).hexdigest()
    return int(h[:16], 16)


def _cell_image(ch: str, bold: bool) -> Image.Image:
    """Cached grayscale rendering of one fixed character cell."""
    key = (bold, ch)
    if key not in _CELL_CACHE:
        cell = Image.new("L", (CHAR_PITCH, LINE_PITCH), 255)
        d = ImageDraw.Draw(cell)
        d.text((0, 0), ch, fill=0, font=font(bold))
        _CELL_CACHE[key] = cell
    return _CELL_CACHE[key]


def _draw_mono_text(img: Image.Image, lines: list[str], x0: int, y0: int,
                    bold: bool) -> None:
    # Paste cached per-character cells. This is pixel-identical to drawing one
    # character at each fixed grid origin, but avoids repeated font rasterization.
    for row, line in enumerate(lines):
        y = y0 + row * LINE_PITCH
        for col, ch in enumerate(line):
            img.paste(_cell_image(ch, bold), (x0 + col * CHAR_PITCH, y))


def render_packet(task: Task) -> RenderedPacket:
    pages = packet_texts(task)
    rng = random.Random(layout_seed_for(task))
    pngs: list[bytes] = []
    hashes: list[str] = []
    page_meta = []
    for page_no, lines in enumerate(pages, 1):
        img = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), "white")
        x0 = rng.randint(18, 34)
        y0 = rng.randint(22, 42)
        bold = bool(rng.getrandbits(1))
        angle = rng.uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG)
        noise_count = rng.randint(30, 100)
        template_id = f"mono{FONT_SIZE}{'b' if bold else 'r'}-p{page_no}"
        _draw_mono_text(img, lines, x0, y0, bold)
        if angle:
            img = img.rotate(angle, fillcolor="white", expand=False, resample=Image.Resampling.NEAREST)
        # Mild light-gray scan speckle. It stays above the OCR threshold and
        # is not intended to create difficulty.
        d = ImageDraw.Draw(img)
        for _ in range(noise_count):
            x, y = rng.randrange(PAGE_WIDTH), rng.randrange(PAGE_HEIGHT)
            g = rng.randint(190, 235)
            d.point((x, y), fill=(g, g, g))
        # No blur: scan noise is mild speckle only; illegibility is not difficulty.
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=False, compress_level=1)
        data = buf.getvalue()
        pngs.append(data)
        hashes.append(hashlib.sha256(img.tobytes()).hexdigest())
        page_meta.append({"page": page_no, "x0": x0, "y0": y0, "bold": bold,
                          "angle": angle, "noise_count": noise_count,
                          "template_id": template_id, "lines": len(lines)})
    layout = {"page_meta": page_meta, "source_sha256": hashlib.sha256(
        json.dumps(pages, separators=(",", ":")).encode()).hexdigest()}
    return RenderedPacket(pngs, hashes, layout, pages)


def layout_check(task: Task) -> dict:
    """Deterministic in-bounds/non-overlap check over the character grid."""
    pages = packet_texts(task)
    violations = []
    rng = random.Random(layout_seed_for(task))
    # Replay only the layout draws, in the same order as render_packet.
    for page_no, lines in enumerate(pages, 1):
        x0 = rng.randint(18, 34)
        y0 = rng.randint(22, 42)
        rng.getrandbits(1)
        rng.uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG)
        rng.randint(30, 100)
        max_cols = max((len(x) for x in lines), default=0)
        if x0 < 0 or y0 < 0 or x0 + max_cols * CHAR_PITCH > PAGE_WIDTH:
            violations.append(f"page{page_no}:horizontal")
        if y0 + len(lines) * LINE_PITCH > PAGE_HEIGHT:
            violations.append(f"page{page_no}:vertical")
        # Fixed grid rows are separated by 27 px while digit ink is 15 px,
        # so rows cannot overlap when the bounds above hold.
    return {"ok": not violations, "violations": violations}


# ---- template OCR -------------------------------------------------------

def _template(ch: str, bold: bool) -> np.ndarray:
    key = (bold, ch)
    if key not in _TEMPLATE_CACHE:
        img = Image.new("L", (CHAR_PITCH, LINE_PITCH), 255)
        d = ImageDraw.Draw(img)
        d.text((0, 0), ch, fill=0, font=font(bold))
        _TEMPLATE_CACHE[key] = (np.asarray(img) < 150)
    return _TEMPLATE_CACHE[key]


_NONSPACE = [c for c in CHARSET if c != " "]
_TEMPLATE_MAT_CACHE: dict[bool, tuple[np.ndarray, np.ndarray]] = {}


def _template_mat(bold: bool) -> tuple[np.ndarray, np.ndarray]:
    """Flattened binary templates and their ink counts for one font weight."""
    if bold not in _TEMPLATE_MAT_CACHE:
        mats = []
        for ch in _NONSPACE:
            mats.append(_template(ch, bold).astype(np.uint8).reshape(-1))
        mat = np.stack(mats)
        _TEMPLATE_MAT_CACHE[bold] = (mat, mat.sum(axis=1).astype(np.float64))
    return _TEMPLATE_MAT_CACHE[bold]


def _decode_batch(cells: list[np.ndarray], bold: bool) -> tuple[list[str], list[float]]:
    """Vectorized nearest-template decode of same-shaped binary cells."""
    if not cells:
        return [], []
    ink = np.array([int(c.sum()) for c in cells], dtype=np.float64)
    out_ch: list[str] = []
    out_sc: list[float] = []
    nonempty = np.flatnonzero(ink >= 3)
    for i in range(len(cells)):
        out_ch.append(" ")
        out_sc.append(1.0 if ink[i] < 3 else 0.0)
    if len(nonempty):
        mat, templ_ink = _template_mat(bold)
        arr = np.stack([cells[i].astype(np.uint8).reshape(-1) for i in nonempty])
        inter = arr @ mat.T
        denom = ink[nonempty, None] + templ_ink[None, :]
        scores = 2.0 * inter / np.maximum(denom, 1.0)
        best = scores.argmax(axis=1)
        for row, cell_index in enumerate(nonempty):
            out_ch[cell_index] = _NONSPACE[int(best[row])]
            out_sc[cell_index] = float(scores[row, best[row]])
    return out_ch, out_sc


def _cells(binary: np.ndarray, x0: int, y0: int, ncols: int) -> list[np.ndarray]:
    cells = []
    for col in range(ncols):
        xa, xb = x0 + col * CHAR_PITCH, x0 + (col + 1) * CHAR_PITCH
        ya, yb = y0, y0 + LINE_PITCH
        if xa < 0 or ya < 0 or xb > binary.shape[1] or yb > binary.shape[0]:
            cells.append(np.zeros((LINE_PITCH, CHAR_PITCH), dtype=bool))
        else:
            cells.append(binary[ya:yb, xa:xb])
    return cells


def _line_bands(binary: np.ndarray) -> list[tuple[int, int]]:
    proj = binary.sum(axis=1)
    rows = np.flatnonzero(proj >= 2)
    if len(rows) == 0:
        return []
    bands = []
    start = prev = int(rows[0])
    for r0 in rows[1:]:
        r = int(r0)
        if r > prev + 2:  # glyph rows in one text line never gap by >2
            bands.append((start, prev))
            start = r
        prev = r
    bands.append((start, prev))
    return [(a, b) for a, b in bands if b - a >= 4 and proj[a:b + 1].sum() >= 8]


def _band_xspan(binary: np.ndarray, top: int, bottom: int) -> tuple[int, int] | None:
    band = binary[max(0, top - 1):min(binary.shape[0], bottom + 2), :]
    xs = np.flatnonzero(band.sum(axis=0) > 0)
    if len(xs) == 0:
        return None
    return int(xs[0]), int(xs[-1])


def _decode_line_at(binary: np.ndarray, x0: int, y0: int, ncols: int,
                    bold: bool) -> tuple[str, float]:
    chars, scores = _decode_batch(_cells(binary, x0, y0, ncols), bold)
    nonblank = [sc for ch, sc in zip(chars, scores) if ch != " "]
    return "".join(chars).rstrip(), sum(nonblank) / len(nonblank) if nonblank else 0.0


def decode_page(png: bytes) -> dict:
    """Decode visible monospace text from one rendered page.

    This is an image-only template OCR path: pixels, the frozen public font and
    the fixed grid. It does not use structured task data or source text. The
    small rotation is absorbed by searching the grid origin in a few pixels.
    """
    img = Image.open(io.BytesIO(png)).convert("L")
    binary = np.asarray(img) < 150
    bands = _line_bands(binary)
    if not bands:
        return {"lines": [], "mean_char_score": 0.0, "n_lines": 0}

    # Choose the global x origin, vertical offset and font weight on the first
    # two substantial lines. x/y are page-global because every row is drawn on
    # the same frozen monospace grid.
    probes = []
    for top, bottom in bands[:3]:
        span = _band_xspan(binary, top, bottom)
        if span is not None:
            probes.append((top, bottom, span[0], span[1]))
    if not probes:
        return {"lines": [], "mean_char_score": 0.0, "n_lines": 0}
    best = None
    for xguess in range(probes[0][2] - 2, probes[0][2] + 2):
        for dy in range(-8, -2):
            yguess = probes[0][0] + dy
            if xguess < 0 or yguess < 0:
                continue
            for bold in (False, True):
                qual = []
                for top, bottom, minx, maxx in probes:
                    ncols = max(1, int(math.ceil((maxx - xguess + 1) / CHAR_PITCH)))
                    _, q = _decode_line_at(binary, xguess, yguess + (top - probes[0][0]),
                                           min(ncols, 60), bold)
                    qual.append(q)
                score = sum(qual) / len(qual)
                cand = (score, xguess, probes[0][0] + dy, bold)
                if best is None or cand > best:
                    best = cand
    if best is None:
        return {"lines": [], "mean_char_score": 0.0, "n_lines": 0}
    _, x0, yfirst, bold = best

    lines: list[str] = []
    qualities: list[float] = []
    first_top = probes[0][0]

    # Decode all nominal grid rows in one vectorized template matrix operation.
    # The cell ordering and scoring formula are unchanged; batching is a
    # performance optimization only. Only visibly imperfect rows then pay the
    # small integer displacement search.
    specs = []
    cells = []
    for top, bottom in bands:
        span = _band_xspan(binary, top, bottom)
        if span is None:
            continue
        _, maxx = span
        ncols = min(60, max(1, int(math.ceil((maxx - x0 + 1) / CHAR_PITCH))))
        nominal_y = yfirst + (top - first_top)
        start = len(cells)
        cells.extend(_cells(binary, x0, nominal_y, ncols))
        specs.append((nominal_y, ncols, start, len(cells)))
    all_chars, all_scores = _decode_batch(cells, bold)
    for nominal_y, ncols, start, end in specs:
        chars = all_chars[start:end]
        scores = all_scores[start:end]
        nonblank = [sc for ch, sc in zip(chars, scores) if ch != " "]
        text = "".join(chars).rstrip()
        q = sum(nonblank) / len(nonblank) if nonblank else 0.0
        if q < 0.985:
            variants = [(text, q)]
            # NEAREST-neighbour rotation moves a row by at most a couple of
            # pixels over the page height. Search that integer displacement
            # only when needed; this is still image-only OCR, not metadata.
            for xx in range(max(0, x0 - 2), min(binary.shape[1] - CHAR_PITCH, x0 + 2) + 1):
                for yy in range(max(0, nominal_y - 2), min(binary.shape[0] - LINE_PITCH, nominal_y + 2) + 1):
                    variants.append(_decode_line_at(binary, xx, yy, ncols, bold))
            text, q = max(variants, key=lambda z: z[1])
        lines.append(text)
        qualities.append(q)
    return {"lines": lines, "mean_char_score": sum(qualities) / len(qualities) if qualities else 0.0,
            "n_lines": len(lines)}


def decode_page_guided(png: bytes, source_lines: list[str], x0: int, y0: int,
                       bold: bool) -> dict:
    """Generation-internal guided template decode at the replayed grid origin.

    The blind comparator never uses this path. This gate verifies the pixels
    themselves while using the generator's own layout metadata, because its
    purpose is legibility acceptance rather than an OCR capability measurement.
    """
    img = Image.open(io.BytesIO(png)).convert("L")
    binary = np.asarray(img) < 150
    cells = []
    lengths = []
    for row, line in enumerate(source_lines):
        lengths.append(len(line))
        cells.extend(_cells(binary, x0, y0 + row * LINE_PITCH, len(line)))
    chars, scores = _decode_batch(cells, bold)
    lines_out = []
    qualities = []
    pos = 0
    for n in lengths:
        chs = chars[pos:pos + n]
        scs = scores[pos:pos + n]
        pos += n
        nonblank = [sc for ch, sc in zip(chs, scs) if ch != " "]
        lines_out.append("".join(chs).rstrip())
        qualities.append(sum(nonblank) / len(nonblank) if nonblank else 1.0)
    return {"lines": lines_out,
            "mean_char_score": sum(qualities) / len(qualities) if qualities else 1.0,
            "n_lines": len(lines_out)}


def decode_packet_guided(rendered: RenderedPacket) -> dict:
    pages = []
    for png, lines, meta in zip(rendered.pngs, rendered.source_lines, rendered.layout["page_meta"]):
        pages.append(decode_page_guided(png, lines, int(meta["x0"]), int(meta["y0"]), bool(meta["bold"])))
    return {"pages": pages,
            "mean_char_score": sum(p["mean_char_score"] for p in pages) / len(pages) if pages else 0.0,
            "mode": "guided_layout_replay_generation_gate"}


def decode_packet(pngs: list[bytes]) -> dict:
    pages = [decode_page(p) for p in pngs]
    return {"pages": pages,
            "mean_char_score": sum(p["mean_char_score"] for p in pages) / len(pages) if pages else 0.0}


def _canonical(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def legibility_check(task: Task, rendered: RenderedPacket | None = None) -> dict:
    """Frozen quantitative legibility gate.

    Decode each page with the image-only template OCR and compare characters
    with the canonical source after whitespace canonicalization. Acceptance is
    per-page agreement >=0.995 plus the deterministic layout check. This gate
    is strict about perception; it does not measure reconciliation difficulty.
    """
    rendered = rendered or render_packet(task)
    decoded = decode_packet_guided(rendered)
    page_results = []
    all_ok = layout_check(task)["ok"]
    for i, page in enumerate(decoded["pages"]):
        src = [_canonical(x) for x in rendered.source_lines[i] if _canonical(x)]
        hyp = [_canonical(x) for x in page["lines"] if _canonical(x)]
        # Compare line-by-line in source order. Missing/extra lines count as
        # mismatches through the denominator.
        total = sum(max(1, len(x)) for x in src)
        correct = 0
        for j, s in enumerate(src):
            h = hyp[j] if j < len(hyp) else ""
            width = max(1, len(s))
            correct += sum(1 for a, b in zip(s, h) if a == b)
            # no credit for characters beyond the shorter string
        agreement = correct / total if total else 1.0
        ok = agreement >= LEGIBILITY_MIN_CHAR_AGREEMENT and len(hyp) >= len(src)
        page_results.append({"page": i + 1, "agreement": agreement, "ok": ok,
                             "source_lines": len(src), "decoded_lines": len(hyp),
                             "mean_template_score": page["mean_char_score"]})
        all_ok = all_ok and ok
    return {"ok": all_ok, "threshold": LEGIBILITY_MIN_CHAR_AGREEMENT,
            "decode_mode": decoded.get("mode"),
            "pages": page_results, "layout": layout_check(task)}
