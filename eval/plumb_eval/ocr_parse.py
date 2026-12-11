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

# Longest-edge upscale before OCR. The scan's body type is small print type,
# far under Tesseract's design resolution; Lanczos upscaling separates the
# single-space column gaps. Grayscale, no binarization: hard thresholding at
# this size merges adjacent columns. Two independent upscales are OCR'd and
# parsed independently (R43); the scan is accepted only when both passes
# produce identical values for every field. Any disagreement or single-pass
# miss is a parse miss, so silent host-dependent wrong values become
# explicit misses instead of hidden errors.
UPSCALE = 3
# R44: the independent pair is segmentation-mode diversity at fixed upscale
# (modes 4 and 3), replacing R43's upscale pair after harness diagnosis
# showed a rasterization-dependent digit confusion at 4x. Mode 4 remains the
# R42-pinned primary invocation; mode 3 is the audit-offered second pass.
OCR_CONFIGS = ((UPSCALE, "4"), (UPSCALE, "3"))

# R43 coordinate reconstruction. Tesseract's word segmentation of money
# tokens at comma/digit boundaries is host- and version-dependent: one
# printed number can arrive as two TSV words. Numeric tokens contain zero
# whitespace in the print, so every gap inside what Tesseract reports as two
# numeric fragments is a segmentation artifact. Measured phantom-split gaps
# reach at most 4.7 original-image pixels (overlaps count as negative),
# while real column gaps are structurally at least two space advances of the
# public print font: the percent column is always exactly five characters in
# a width-6 field plus a separator space. Fragments whose gap is at most
# FRAGMENT_MERGE_TAU are concatenated in x order; a gap strictly inside the
# margin band (tau, COLUMN_GAP_MIN) is ambiguous and fails closed. Geometry
# decides grouping only - never digit content.
FRAGMENT_MERGE_TAU = 5.0
COLUMN_GAP_MIN = 6.0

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


def tesseract_argv(exe: str, psm: str = TESSERACT_PSM) -> list[str]:
    """The exact OCR invocation, factored pure so the test suite can capture
    and pin it. R43 closes R42's constant-only bypass: mutating the
    invocation away from the pinned page-segmentation mode is now observable
    by test regardless of what `TESSERACT_PSM` says."""
    return [exe, "stdin", "stdout", "--psm", psm, "tsv"]


def parse_provenance() -> dict[str, object]:
    """Parse provenance with the exact instrument fingerprint and support lane.

    Native-host output may be diagnostic, but only a fingerprint accepted by
    ``assert_canonical_environment`` may be cited as live-OCR evidence (R46).
    """
    import platform

    from plumb_eval.ocr_environment import instrument_fingerprint, support_lane
    try:
        version = tesseract_version()
    except TesseractUnavailable:
        version = None
    return {
        "tesseract_version": version,
        "psm": TESSERACT_PSM,
        "ocr_configs": [list(c) for c in OCR_CONFIGS],
        "fragment_merge_tau": FRAGMENT_MERGE_TAU,
        "column_gap_min": COLUMN_GAP_MIN,
        "platform": platform.platform(),
        "instrument_fingerprint": instrument_fingerprint(),
        "support_lane": support_lane(),
    }


def _tesseract_tsv(png: bytes, upscale: int, psm: str = TESSERACT_PSM) -> str:
    """Run Tesseract once at one upscale; fail closed on any engine error."""
    exe = shutil.which("tesseract")
    if exe is None:
        raise TesseractUnavailable(
            "tesseract binary not found on PATH; arm A3 cannot run and no "
            "OCR output may be treated as a parse miss series")
    from PIL import Image
    img = Image.open(io.BytesIO(png)).convert("L")
    img = img.resize((img.width * upscale, img.height * upscale),
                     Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    proc = subprocess.run(
        tesseract_argv(exe, psm), input=buf.getvalue(), capture_output=True)
    if proc.returncode != 0:
        raise TesseractError(
            f"tesseract exited {proc.returncode}: "
            f"{proc.stderr.decode(errors='replace')[:200]}")
    return proc.stdout.decode()


def _tsv_word_lines(tsv: str, upscale: int) -> list[list[tuple[float, float, str]]]:
    """TSV text -> one sorted word-box list per printed line, at 1x scale.

    Each word is ``(left, right, text)`` in original-image pixels. Words are
    grouped by Tesseract's (block, paragraph, line) keys and sorted
    left-to-right inside each line.
    """
    rows = list(csv.DictReader(io.StringIO(tsv), delimiter="\t"))
    grouped: dict[tuple[int, int, int], list[tuple[float, float, str]]] = {}
    order: list[tuple[int, int, int]] = []
    for r in rows:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        key = (int(r["block_num"]), int(r["par_num"]), int(r["line_num"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        left = int(r["left"]) / upscale
        right = (int(r["left"]) + int(r["width"])) / upscale
        grouped[key].append((left, right, text))
    return [sorted(grouped[key]) for key in sorted(order)]


# A numeric fragment is any token made only of digits, separators and a
# sign - including bare digits, because Tesseract can split one printed
# number into a separator-bearing piece and a bare-digit piece. Content
# validation happens after grouping; grouping only concatenates.
_NUMFRAG = re.compile(r"^-?[\d,\.]+$")


def _is_numfrag(tok: str) -> bool:
    return bool(_NUMFRAG.match(_clean_tok(tok)))


def rebuild_line(words: list[tuple[float, float, str]]) -> str | None:
    """Coordinate-aware reconstruction of one printed line (R43).

    Consecutive numeric fragments whose horizontal gap is at most
    ``FRAGMENT_MERGE_TAU`` original-image pixels are concatenated in x
    order: numeric tokens contain zero whitespace in the print, so such a
    gap is always a Tesseract segmentation artifact. A numeric-numeric gap
    strictly inside the margin band (tau, ``COLUMN_GAP_MIN``) can be neither
    confirmed artifact nor confirmed column boundary, so the line is
    ambiguous and fails closed (``None``) rather than guessing. Gaps at or
    above ``COLUMN_GAP_MIN`` are real column boundaries - the percent column
    is structurally padded by at least two space advances. Every digit in
    the output is a digit Tesseract read; geometry decides only grouping.
    """
    out: list[str] = []
    pending: tuple[float, str] | None = None  # (right edge, merged text)
    ambiguous = False
    ordered = sorted(words)
    # R45: numbered single-value summary lines (the G702 lines and the
    # contract-sum line) carry exactly one money value after the label
    # colon, so no column boundary can exist inside their numeric tail.
    # A numeric-numeric gap there can only be a segmentation artifact, and
    # digit extraction concatenates the tail regardless of grouping - the
    # margin-band ambiguity rule applies only where a column boundary can
    # exist: multi-column G703 rows.
    single_value_line = bool(re.match(r"^\d+[.,]$", ordered[0][2])) if ordered else False
    for left, right, text in ordered:
        if pending is not None and _is_numfrag(pending[1]) and _is_numfrag(text):
            gap = left - pending[0]
            if gap <= FRAGMENT_MERGE_TAU or single_value_line:
                pending = (max(pending[0], right), pending[1] + text)
                continue
            if gap < COLUMN_GAP_MIN:
                ambiguous = True
        if pending is not None:
            out.append(pending[1])
        pending = (right, text)
    if pending is not None:
        out.append(pending[1])
    if ambiguous:
        return None
    return " ".join(out)


def lines_from_tsv(tsv: str, upscale: int = UPSCALE) -> list[str]:
    """Reconstruct printed lines from already observed TSV bytes.

    This pure parser-regression path is fixture-compatible and platform
    independent. It makes no claim that any future live engine will emit the
    same TSV; live-engine evidence is separately canonical-environment gated.
    """
    lines = []
    for words in _tsv_word_lines(tsv, upscale):
        rebuilt = rebuild_line(words)
        if rebuilt is not None:
            lines.append(rebuilt)
    return lines


def ocr_lines(png: bytes, upscale: int = UPSCALE,
              psm: str = TESSERACT_PSM) -> list[str]:
    """OCR a scan PNG into one string per printed line.

    Coordinate-aware: TSV word boxes are scaled back to 1x and numeric
    fragments regrouped by measured gap geometry before tokenization (R43).
    A line whose fragment geometry is ambiguous fails closed: it is dropped
    from the output, so the scan misses the parse rather than guessing.
    Raises rather than returning partial or empty output when Tesseract
    cannot run. This is the diagnostic/native primitive; evidence callers use
    ``payapp_from_scan_evidence`` so a host engine cannot be silently
    substituted for the canonical instrument.
    """
    return lines_from_tsv(_tesseract_tsv(png, upscale, psm), upscale)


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


def _payapp_key(app) -> str:
    import json
    return json.dumps(app.model_dump(mode="json"), sort_keys=True)


def payapp_from_scan_evidence(png: bytes, ctx=None):
    """Canonical-environment live-OCR evidence path.

    This is the only function whose live render+OCR+parse result may be cited
    as reproducible instrument evidence. It validates the complete positive
    environment fingerprint before invoking the unchanged multi-pass parser;
    a missing or wrong runtime fails closed before host OCR can be substituted.
    """
    from plumb_eval.ocr_environment import assert_canonical_environment
    assert_canonical_environment()
    return payapp_from_scan(png, ctx)


def payapp_from_scan(png: bytes, ctx=None):
    """Arm A3's full path: scan PNG bytes -> OCR -> PayApplication or None.

    Multi-pass disagreement control (R43/R44): the scan is OCR'd at each
    (upscale, segmentation-mode) configuration in ``OCR_CONFIGS`` and parsed
    independently. The scan is accepted only when every pass produces a
    parse and all passes agree exactly on every field; any disagreement or
    single-pass miss is a parse miss (``None``), so host-dependent engine
    error becomes visible in the miss count rather than hidden in wrong
    values. Takes only the PNG bytes and the context (unused; see `parse`).
    It reads no gold, no expected verdict, and no task metadata.
    """
    results = [parse(ocr_lines(png, upscale, psm), ctx)
               for upscale, psm in OCR_CONFIGS]
    if any(r is None for r in results):
        return None
    if len({_payapp_key(r) for r in results}) != 1:
        return None
    return results[0]
