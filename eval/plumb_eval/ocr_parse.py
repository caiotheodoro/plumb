"""Arm A3 (issue #23, R40): Tesseract TSV + layout parser -> PayApplication.

The official scan prints a fixed layout: five G702 lines, then one G703 row
per schedule-of-values line (``description:22s`` followed by percent and
right-aligned money columns; ``forge/src/plumb_forge/generate.py``). This
module reads that layout back with Tesseract and regexes, with no model and
no gold: the parser never sees ``task.payapp``, ``task.expected``, or any
task metadata. Descriptions snap to the union of the public generator
vocabularies (``WORK`` and ``WORK_V07``) within edit distance 2 - the same
public-vocabulary use the v0.6 comparator makes of the public font and grid.
The union is static generator code, not per-task information: it is identical
for every scan and is the only version-agnostic vocabulary available when the
parser is forbidden to read benchmark-version metadata. An unmatched or
ambiguous row is a parse miss (``None``), never a guess: CONTRACTS.md scores
a parse miss as a wrong verdict.

Separator repair: the renderer prints every money column with exactly two
decimals and percent with exactly three. Tesseract's dominant confusion on
this bitmap font is ',' read as '.' or the reverse; the digits themselves
are what it read. The parser therefore takes the digit string and places
the decimal point by the printed format. A missing or misread digit is not
repairable and stays a wrong value or a parse miss - the repair never
invents digits.

Fail closed: if the Tesseract binary is absent or errors, `ocr_lines`
raises rather than emitting anything scoreable. Tesseract output is
host-dependent (issue #23 pitfalls); the version and ``--psm`` are recorded
by `tesseract_version` for the freeze, with the page-segmentation mode fixed
as ``TESSERACT_PSM``.

The contract sum printed on the scan is not part of the extraction schema:
the oracle takes it from ``ctx``, as for arms A1 and A2.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess

# Longest-edge upscale before OCR. The scan's body type is a 14px bitmap
# font, far under Tesseract's design resolution; 3x Lanczos is the smallest
# upscale that separates the single-space column gaps in testing. Grayscale,
# no binarization: hard thresholding at this size merges adjacent columns.
UPSCALE = 3

# Tesseract page-segmentation mode 4: a single column of text of variable
# sizes. That is the printed form's actual layout. Mode 6 (one uniform
# block) is the wrong segmentation prior for this form and is host-unstable:
# Tesseract 5.5.0 on Ubuntu 26.04 read the fixed-width percent `1.050` as
# `1.0050` in two clean scans while Tesseract 4.1.1 did not. Mode 4
# round-tripped all 30 clean test scans under both versions in
# premeasurement harness diagnosis. This is an OCR-engine harness choice,
# not a benchmark outcome.
TESSERACT_PSM = "4"

# A numeric token keeps at least one separator character. A token reduced
# to bare digits cannot be told from line noise without inventing digits,
# so it is not numeric input (the row then misses the parse).
_NUMISH = re.compile(r"^-?(?=.*[.,])[\d,\.]+$")
_EDGE_NOISE = re.compile(r"^[^\d\-]+|[^\d]+$")

G702_PREFIXES = {
    "2": "completed_stored",
    "4": "less_retainage",
    "6": "prior_payments",
    "8": "current_due",
}
# The line-number prefix is punctuation exposed to the same ',' vs '.'
# confusion as every other separator on the scan, so the digit carries the
# label and the separator is not trusted. Row lines never start with a
# digit, and the contract-sum line ("1") is not an extraction field.
_G702_LINE = re.compile(r"^([2468])[.,]\s")
G703_HEADER = "SCHEDULE OF VALUES"


class TesseractUnavailable(RuntimeError):
    """The tesseract binary is not installed or not on PATH."""


class TesseractError(RuntimeError):
    """Tesseract ran but failed; nothing scoreable may be produced."""


def tesseract_version() -> str:
    """The exact version string the freeze must record (host-dependent arm)."""
    exe = shutil.which("tesseract")
    if exe is None:
        raise TesseractUnavailable(
            "tesseract binary not found on PATH; arm A3 cannot run and no "
            "OCR output may be treated as a parse miss series")
    out = subprocess.run([exe, "--version"], capture_output=True, check=True)
    return out.stdout.decode().splitlines()[0].strip()


def ocr_lines(png: bytes) -> list[str]:
    """OCR a scan PNG into one string per printed line.

    Words are grouped by Tesseract's (block, paragraph, line) keys and
    sorted left-to-right inside each line. Raises rather than returning
    partial or empty output when Tesseract cannot run.
    """
    exe = shutil.which("tesseract")
    if exe is None:
        raise TesseractUnavailable(
            "tesseract binary not found on PATH; arm A3 cannot run and no "
            "OCR output may be treated as a parse miss series")
    from PIL import Image
    img = Image.open(io.BytesIO(png)).convert("L")
    img = img.resize((img.width * UPSCALE, img.height * UPSCALE),
                     Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    proc = subprocess.run(
        [exe, "stdin", "stdout", "--psm", TESSERACT_PSM, "tsv"],
        input=buf.getvalue(), capture_output=True)
    if proc.returncode != 0:
        raise TesseractError(
            f"tesseract exited {proc.returncode}: "
            f"{proc.stderr.decode(errors='replace')[:200]}")
    rows = list(csv.DictReader(io.StringIO(proc.stdout.decode()), delimiter="\t"))
    grouped: dict[tuple[int, int, int], list[tuple[int, str]]] = {}
    order: list[tuple[int, int, int]] = []
    for r in rows:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        key = (int(r["block_num"]), int(r["par_num"]), int(r["line_num"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append((int(r["left"]), text))
    return [" ".join(w for _, w in sorted(grouped[key])) for key in sorted(order)]


def _edit_distance(a: str, b: str) -> int:
    m = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, m[0] = m[0], i
        for j, cb in enumerate(b, 1):
            prev, m[j] = m[j], min(m[j] + 1, m[j - 1] + 1,
                                   prev + (0 if ca == cb else 1))
    return m[-1]


def _snap_work(desc: str) -> str | None:
    """Unambiguous public-vocabulary snap within edit distance 2, else None.

    ``WORK`` is the v0.2-v0.6 vocabulary and ``WORK_V07`` is the same-position
    v0.7 vocabulary. Both are static public generator constants. Unioning them
    is version-agnostic but task-blind: it adds no information about which scan,
    gold row, benchmark version, or context is being parsed. Exact duplicates
    are collapsed once. Exactly one distinct description may be inside the
    radius-2 snap neighborhood; zero and multiple matches are both parse
    misses, because nearest-distance order must never turn ambiguity into a
    guess.
    """
    from plumb_forge.generate import WORK, WORK_V07
    matches = [w for w in dict.fromkeys(WORK + WORK_V07)
               if _edit_distance(desc, w) <= 2]
    return matches[0] if len(matches) == 1 else None


def _clean_tok(tok: str) -> str:
    return _EDGE_NOISE.sub("", tok)


def _is_num(tok: str) -> bool:
    return bool(_NUMISH.match(_clean_tok(tok)))


def _repair(tok: str, ndec: int) -> float:
    """Digits plus the printed format's decimal count. Separators carry no
    information (thousands commas and the decimal point are fixed by the
    layout); a token with too few digits to fill the format is a misread and
    raises rather than being padded - padding would invent digits."""
    t = _clean_tok(tok)
    neg = t.startswith("-")
    digits = re.sub(r"[^\d]", "", t)
    if len(digits) < ndec + 1:
        raise ValueError(f"too few digits in {tok!r} for a {ndec}-decimal field")
    v = float(digits[:-ndec] + "." + digits[-ndec:])
    return -v if neg else v


def _digits(tok: str) -> str:
    return re.sub(r"[^\d]", "", _clean_tok(tok))


def _signed_digits(tok: str) -> tuple[str, bool]:
    t = _clean_tok(tok)
    return re.sub(r"[^\d]", "", t), t.startswith("-")


def _money_from_digits(digits: str, neg: bool = False) -> float:
    if len(digits) < 3:
        raise ValueError("too few digits for a cent-precision money field")
    v = float(digits[:-2] + "." + digits[-2:])
    return -v if neg else v


def _fit_row(nums: list[str]) -> tuple[float, float, float, float, float] | None:
    """Positional column repair for one G703 row.

    With exactly five numeric tokens the columns are repaired in place.
    With four, exactly one adjacent pair merged. The merge is repairable
    only when it involves the percent column, because percent is the one
    fixed-width column: exactly four digits (one before the decimal point,
    three after), and the leading digit is 0 or 1 on every form the
    generator prints. Money-money merges carry no such constraint and stay
    parse misses. If more than one split validates, the row is ambiguous
    and misses rather than guessing.
    """
    if len(nums) == 5:
        try:
            sd = [_signed_digits(t) for t in nums]
            return (_money_from_digits(sd[0][0], sd[0][1]),
                    _pct_from_digits(sd[1][0]),
                    _money_from_digits(sd[2][0], sd[2][1]),
                    _money_from_digits(sd[3][0], sd[3][1]),
                    _money_from_digits(sd[4][0], sd[4][1]))
        except ValueError:
            return None
    if len(nums) != 4:
        return None
    cands = []
    # Merge of (contract_amount, percent): percent is the last 4 digits of
    # the merged token's digit string, contract amount the rest.
    d0, neg0 = _signed_digits(nums[0])
    if len(d0) >= 7 and d0[-4] in "01":
        try:
            cands.append((_money_from_digits(d0[:-4], neg0),
                          _pct_from_digits(d0[-4:]),
                          _money_from_digits(*_signed_digits(nums[1])),
                          _money_from_digits(*_signed_digits(nums[2])),
                          _money_from_digits(*_signed_digits(nums[3]))))
        except ValueError:
            pass
    # Merge of (percent, this_period): percent is the first 4 digits.
    d1, _neg1 = _signed_digits(nums[1])
    if len(d1) >= 7 and d1[0] in "01":
        try:
            cands.append((_money_from_digits(*_signed_digits(nums[0])),
                          _pct_from_digits(d1[:4]),
                          _money_from_digits(d1[4:]),
                          _money_from_digits(*_signed_digits(nums[2])),
                          _money_from_digits(*_signed_digits(nums[3]))))
        except ValueError:
            pass
    cands = [c for c in cands if 0.0 <= c[1] < 1.2]
    return cands[0] if len(cands) == 1 else None


def _pct_from_digits(digits: str) -> float:
    if len(digits) != 4:
        raise ValueError("percent is the fixed-width column: exactly 4 digits")
    return float(digits[0] + "." + digits[1:])


def parse(lines: list[str], ctx=None):
    """Parse OCR'd scan lines into a PayApplication; None is a parse miss.

    ``ctx`` is accepted so the call site matches the other arms' oracle
    join; it is not read. Nothing in the parse touches gold, task metadata,
    or the context: the extraction schema has no contract-sum field, and
    the oracle takes the contract sum from the context exactly as it does
    for arms A1 and A2.
    """
    from plumb_forge.schema import PayApplication, SOVLine
    _ = ctx
    summary: dict[str, float] = {}
    rows: list[SOVLine] = []
    in_g703 = False
    for raw in lines:
        line = raw.strip()
        if G703_HEADER in line:
            in_g703 = True
            continue
        if not in_g703:
            m = _G702_LINE.match(line)
            if m:
                # One number per G702 line, after its label colon.
                tail = line.split(":", 1)[-1] if ":" in line else line[2:]
                try:
                    summary[G702_PREFIXES[m.group(1)]] = _repair(tail.strip(), 2)
                except ValueError:
                    return None
            # Numbered non-schema lines (the contract sum) and the title
            # are not extraction fields.
            continue
        # In the G703 section a line carrying numeric tokens is a row
        # candidate. If it cannot be parsed in full the scan missed.
        toks = line.split()
        i = 0
        while i < len(toks) and not _is_num(toks[i]):
            i += 1
        if i == len(toks):
            continue  # stamp or caption text with no numeric content
        desc = " ".join(toks[:i])
        # Digitless noise tokens inside the numeric zone (a spurious '+' or
        # stray punctuation between columns) cannot be column values: the
        # printed columns always carry digits. Dropping them removes no
        # information; a digit-bearing noise token stays a parse miss.
        nums = [t for t in toks[i:] if re.search(r"\d", t)]
        snapped = _snap_work(desc) if desc else None
        if snapped is None:
            return None  # unmatched row: parse miss, never a guess
        fitted = _fit_row(nums)
        if fitted is None:
            return None
        (contract_amount, percent_complete, this_period,
         cumulative, balance) = fitted
        rows.append(SOVLine(
            description=snapped,
            contract_amount=contract_amount,
            percent_complete=percent_complete,
            this_period=this_period,
            cumulative=cumulative,
            balance=balance,
        ))
    if len(summary) != len(G702_PREFIXES) or not rows:
        return None
    return PayApplication(lines=rows, **summary)


def payapp_from_scan(png: bytes, ctx=None):
    """Arm A3's full path: scan PNG bytes -> OCR -> PayApplication or None.

    Takes only the PNG bytes and the context (unused; see `parse`). It
    reads no gold, no expected verdict, and no task metadata.
    """
    return parse(ocr_lines(png), ctx)
