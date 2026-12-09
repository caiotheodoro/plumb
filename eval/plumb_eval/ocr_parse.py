"""Gold-blind Tesseract TSV parser for the fixed official G702/G703 render.

The parser accepts PNG bytes plus the contract context needed downstream by
the oracle.  It never reads `task.expected`, gold exception identities, or
task internals.  Description snapping uses only the public `WORK` vocabulary
from the generator, the same kind of public layout knowledge the v0.6
comparator used for font/grid constants.
"""

from __future__ import annotations

import csv
import io
import re
import subprocess
from collections import defaultdict
from collections.abc import Iterable

from PIL import Image

from plumb_forge.generate import WORK
from plumb_forge.schema import PayApplication, SOVLine

NUM = r"-?[\d,]+\.\d{2}"
G702 = {
    "2. Total completed + stored:": "completed_stored",
    "4. Less retainage:": "less_retainage",
    "6. Less prior payments:": "prior_payments",
    "8. Current payment due:": "current_due",
}
ROW_RE = re.compile(
    rf"^(?P<desc>.+?)\s+(?P<contract>{NUM})\s+(?P<pct>\d+\.\d{{3}})\s+"
    rf"(?P<period>{NUM})\s+(?P<cum>{NUM})\s+(?P<bal>{NUM})\s*$"
)


def _money(text: str) -> float:
    return float(text.replace(",", ""))


def _ocr_input(png: bytes) -> bytes:
    """Deterministically upscale small renders for Tesseract.

    The frozen official renderer's body font is close to Tesseract's small-text
    floor.  A fixed 2x Lanczos resample is parser-side preprocessing only: it
    uses no task or gold information, and the pinned code commit records it.
    """
    img = Image.open(io.BytesIO(png)).convert("RGB")
    if img.width < 1500:
        img = img.resize((img.width * 2, img.height * 2), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def ocr_lines(png: bytes) -> list[str]:
    """Run Tesseract TSV on PNG bytes and reconstruct printed text lines."""
    proc = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "6", "tsv"],
        input=_ocr_input(png),
        capture_output=True,
        check=True,
    )
    rows = list(csv.DictReader(io.StringIO(proc.stdout.decode()), delimiter="\t"))
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("level") != "5" or not row.get("text", "").strip():
            continue
        grouped[(row["block_num"], row["par_num"], row["line_num"])].append(row)
    lines = []
    for group in grouped.values():
        group.sort(key=lambda r: int(r["left"]))
        top = min(int(r["top"]) for r in group)
        left = min(int(r["left"]) for r in group)
        text = " ".join(r["text"].strip() for r in group if r.get("text", "").strip())
        lines.append((top, left, text))
    return [text for _top, _left, text in sorted(lines) if text]


def _edit_distance(a: str, b: str, cap: int = 2) -> int:
    """Small bounded Levenshtein distance for public-vocabulary snapping."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur.append(val)
            row_min = min(row_min, val)
        if row_min > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def snap_description(text: str, vocabulary: Iterable[str] = WORK, max_distance: int = 2) -> str | None:
    """Snap OCR text to the nearest public work description, or None."""
    text = " ".join(text.strip().split())
    best: tuple[int, str] | None = None
    for word in vocabulary:
        d = 0 if text == word else _edit_distance(text.lower(), word.lower(), max_distance)
        if best is None or d < best[0]:
            best = (d, word)
    if best is not None and best[0] <= max_distance:
        return best[1]
    return None


def parse(lines: list[str], ctx) -> PayApplication | None:
    """Parse reconstructed print lines into a PayApplication.

    `ctx` is part of the downstream interface but is deliberately unused here:
    the parser may not consume context/gold facts.  The original contract sum
    printed in G702 is context-side and is not an extraction field.
    """
    _ = ctx
    summary: dict[str, float] = {}
    sov: list[SOVLine] = []
    in_rows = False
    for raw in lines:
        line = " ".join(raw.strip().split())
        for prefix, field in G702.items():
            if line.startswith(prefix):
                m = re.search(rf"({NUM})\s*$", line)
                if not m:
                    return None
                summary[field] = _money(m.group(1))
        if line.startswith("SCHEDULE OF VALUES"):
            in_rows = True
            continue
        if not in_rows:
            continue
        m = ROW_RE.match(line)
        if not m:
            # Tesseract sometimes merges leading row text into the first money
            # column; a malformed row is a parse miss rather than a repair.
            if re.search(NUM, line):
                return None
            continue
        desc = snap_description(m.group("desc"))
        if desc is None:
            return None
        sov.append(
            SOVLine(
                description=desc,
                contract_amount=_money(m.group("contract")),
                percent_complete=float(m.group("pct")),
                this_period=_money(m.group("period")),
                cumulative=_money(m.group("cum")),
                balance=_money(m.group("bal")),
            )
        )
    if len(summary) != len(G702) or not sov:
        return None
    return PayApplication(lines=sov, **summary)


def parse_png(png: bytes, ctx) -> PayApplication | None:
    """OCR and parse one official render; None is a parse miss."""
    return parse(ocr_lines(png), ctx)
