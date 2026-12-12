"""Extract-then-verify: model transcribes printed fields; oracle detects.

The extractor emits the printed PayApplication JSON. plumb_forge.verify
merges that with ground-truth ContractContext (priors, retainage %, COs,
waivers) and scores against task.expected. CO_EXCEEDED and WAIVER_MISSING
live only on the context — they are not extractor skill.
"""

from __future__ import annotations

import json
import logging

from PIL import Image
from plumb_forge.schema import ExceptionType
from pydantic import BaseModel, Field

from .schema import _json_candidates

_log = logging.getLogger(__name__)

# Shared train/eval longest-edge. Round 0's prose-not-JSON failure was a
# 256px-train vs 760px-eval mismatch; keep both sides on this budget.
# 768 is the Round-2c OCR bet (512 taught structure, not digits).
IMAGE_MAX_SIDE = 768

def resize_image(image, side: int = IMAGE_MAX_SIDE):
    """Downscale longest edge to `side` (shared train/eval pixel budget)."""
    w, h = image.size
    if max(w, h) <= side:
        return image
    scale = side / max(w, h)
    return image.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def render_extract_view(payapp, ctx) -> Image.Image:
    """Clean large-type G702/G703 for the extractor.

    Official `render_app` is 760x900 / 14px + scan noise — that image stays
    the sha256 identity. This view is what train and extract-eval feed the
    VLM. Longest edge is IMAGE_MAX_SIDE so 768px does not crush the type.
    `ctx` is accepted so the call site matches render_app; it is not drawn
    (contract sum is context-side, not an extraction field).
    """
    from PIL import Image, ImageDraw, ImageFont

    _ = ctx
    side = IMAGE_MAX_SIDE
    img = Image.new("RGB", (side, side), "white")
    d = ImageDraw.Draw(img)
    title = ImageFont.load_default(size=22)
    body = ImageFont.load_default(size=20)
    y = 16
    d.text((16, y), "G702 APPLICATION FOR PAYMENT", fill="black", font=title)
    y += 32
    for name, val in (
        ("completed_stored", payapp.completed_stored),
        ("less_retainage", payapp.less_retainage),
        ("prior_payments", payapp.prior_payments),
        ("current_due", payapp.current_due),
    ):
        d.text((16, y), f"{name}: {val:,.2f}", fill="black", font=body)
        y += 28
    y += 8
    d.text((16, y), "G703 SCHEDULE OF VALUES", fill="black", font=title)
    y += 32
    for x, head in ((16, "description"), (260, "amount"), (400, "pct"),
                    (480, "period"), (600, "cumul"), (700, "balance")):
        d.text((x, y), head, fill="black", font=body)
    y += 28
    for line in payapp.lines:
        # Max seen description length is 21 chars; no truncation needed at
        # this column width. Truncating here (used to be [:20]) silently
        # scored the model wrong on fields it read correctly off the image.
        d.text((16, y), str(line.description), fill="black", font=body)
        d.text((260, y), f"{line.contract_amount:,.2f}", fill="black", font=body)
        d.text((400, y), f"{line.percent_complete:.3f}", fill="black", font=body)
        d.text((480, y), f"{line.this_period:,.2f}", fill="black", font=body)
        d.text((600, y), f"{line.cumulative:,.2f}", fill="black", font=body)
        d.text((700, y), f"{line.balance:,.2f}", fill="black", font=body)
        y += 26
        if y > side - 28:
            break
    return img


def extract_image_png(payapp, ctx) -> bytes:
    """PNG bytes of the large-type extract view."""
    import io
    buf = io.BytesIO()
    render_extract_view(payapp, ctx).save(buf, format="PNG")
    return buf.getvalue()


EXTRACT_PROMPT = (
    "Transcribe the attached G702/G703 pay application image into JSON. "
    "Copy every number exactly as printed, including every decimal digit, "
    "but write it as a plain JSON number: drop thousands-separator commas "
    "(1,234.56 -> 1234.56). Do not round, do not judge, do not compute, "
    "do not explain. Emit ONLY this schema: "
    '{"lines": [{"description": string, "contract_amount": number, '
    '"percent_complete": number, "this_period": number, "cumulative": number, '
    '"balance": number}], "completed_stored": number, "less_retainage": number, '
    '"prior_payments": number, "current_due": number}.'
)

# Exception types that fire from ContractContext even with a perfect
# transcription of the printed pay app. Not an extraction metric.
CONTEXT_SIDE_TYPES = frozenset({
    ExceptionType.CO_EXCEEDED, ExceptionType.WAIVER_MISSING,
})

_LINE_FIELDS = (
    "contract_amount", "percent_complete", "this_period", "cumulative", "balance",
)
_SUMMARY_FIELDS = (
    "completed_stored", "less_retainage", "prior_payments", "current_due",
)
_TOL = 0.005


class ExtractionLine(BaseModel):
    description: str = ""
    contract_amount: float = 0.0
    percent_complete: float = 0.0
    this_period: float = 0.0
    cumulative: float = 0.0
    balance: float = 0.0


class ExtractionOut(BaseModel):
    lines: list[ExtractionLine] = Field(default_factory=list)
    completed_stored: float = 0.0
    less_retainage: float = 0.0
    prior_payments: float = 0.0
    current_due: float = 0.0


def parse_extraction(raw: str) -> ExtractionOut | None:
    """Parse a model answer into ExtractionOut; None = parse miss."""
    if not raw:
        return None
    for text in _json_candidates(raw):
        try:
            data = json.loads(text)
        except Exception as e:
            _log.debug("extract JSON decode failed: %s", e)
            continue
        if not isinstance(data, dict) or "lines" not in data:
            continue
        try:
            return ExtractionOut.model_validate(data)
        except Exception as e:
            _log.debug("extract validation failed: %s", e)
            continue
    _log.info("extract parse miss on %d-char output", len(raw) if raw else 0)
    return None


def payapp_from_extraction(ext: ExtractionOut):
    from plumb_forge.schema import PayApplication, SOVLine
    return PayApplication(
        lines=[SOVLine(
            description=ln.description,
            contract_amount=ln.contract_amount,
            percent_complete=ln.percent_complete,
            this_period=ln.this_period,
            cumulative=ln.cumulative,
            balance=ln.balance,
        ) for ln in ext.lines],
        completed_stored=ext.completed_stored,
        less_retainage=ext.less_retainage,
        prior_payments=ext.prior_payments,
        current_due=ext.current_due,
    )


def oracle_from_extraction(ext: ExtractionOut, ctx, rounding: str = "float"):
    """Run the oracle over an extraction under a retainage rounding rule.

    From benchmark v0.4 on, gold retainage is rounded half-up in decimal
    (`plumb_forge.version.ROUNDING`); scoring those tasks with the default
    binary-float rule can disagree with gold on a half-cent retainage even
    when the extraction is perfect. Callers scoring versioned tasks must
    pass `task_rounding(task)`. The default stays "float" so v0.1/v0.2 rows
    rescore byte-identically.
    """
    from plumb_forge.verify import verify
    return verify(payapp_from_extraction(ext), ctx, rounding)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= _TOL


# Diagnostics machinery (decisions R52/R53): which fields missed, not only a
# hit rate. Individual strings are clipped, and whole-line misses are one
# record with a `fields` list rather than the raw extracted payload. There is
# deliberately no global record/byte cap: the record count scales linearly
# with compared line count so exact diagnostics are not dropped (R53).
_MISS_STR_CAP = 160

_MISS_CATEGORIES = (
    "value_mismatch", "description_mismatch", "missing_line",
    "extra_line", "summary_miss", "line_count_mismatch",
)


def _clip(v):
    if isinstance(v, str) and len(v) > _MISS_STR_CAP:
        return v[:_MISS_STR_CAP] + "..."
    return v


def _miss(category, scope, field, line_index=None, copy_index=None,
          description=None, fields=None, gold=None, observed=None) -> dict:
    """One miss record with a fixed key set; inapplicable keys are null."""
    return {
        "category": category,
        "scope": scope,
        "line_index": line_index,
        "copy_index": copy_index,
        "description": _clip(description),
        "field": field,
        "fields": fields,
        "gold": _clip(gold),
        "observed": _clip(observed),
    }


def _copy_indices(lines) -> list[int]:
    """Occurrence-order tiebreak ordinal per line: the k-th occurrence of
    that description in this list's own printed order (0-based). This is a
    matching convention, not physically stable identity (R53)."""
    counts: dict[str, int] = {}
    out = []
    for line in lines:
        copy = counts.get(line.description, 0)
        counts[line.description] = copy + 1
        out.append(copy)
    return out


def field_misses(ext: ExtractionOut, gold_payapp) -> list[dict]:
    """Exactly which fields missed, in deterministic order.

    Derived from the same positional comparisons `field_accuracy` scores
    with: line i is compared to line i, money/percent hit within _TOL
    (inclusive), descriptions hit on exact equality. The ordering is line
    index ascending, description before the numeric fields in
    _LINE_FIELDS order, then the summary fields in _SUMMARY_FIELDS order,
    then at most one informational `line_count_mismatch` record.

    A missing or extra line is a single whole-line record whose `fields`
    list names the six missed fields (description plus _LINE_FIELDS) in
    scoring order, so `n_fields - n_hit` equals the per-field miss count
    implied by the records (whole-line records contribute len(`fields`);
    `line_count_mismatch` contributes nothing — it is informational, not a
    scored field). `copy_index` is the occurrence-order tiebreak ordinal
    `field_prf` uses, on the gold side for missing/mismatched lines and on
    the observed side for extra lines. It is a positional matching
    convention, not physically stable identity: reordering identical
    descriptions or inserting/dropping a line can shift positional
    comparisons, so cascade-shaped records must be read together with
    `line_count_mismatch` and set-based `field_prf` (R53).

    Nonfinite parsed numeric values (`NaN`, `Infinity`, `-Infinity`) are
    scored as misses because `_close` is false for them. Diagnostics carry
    the values unchanged; strict JSON serialization rejects them, while
    Python's default non-strict writer may emit nonstandard tokens (R53).
    """
    misses: list[dict] = []
    gold_lines = gold_payapp.lines
    gold_copy = _copy_indices(gold_lines)
    ext_copy = _copy_indices(ext.lines)
    n = max(len(gold_lines), len(ext.lines))
    for i in range(n):
        gold = gold_lines[i] if i < len(gold_lines) else None
        got = ext.lines[i] if i < len(ext.lines) else None
        if gold is not None and got is None:
            misses.append(_miss(
                "missing_line", "line", None, line_index=i,
                copy_index=gold_copy[i], description=gold.description,
                fields=["description", *_LINE_FIELDS]))
            continue
        if gold is None and got is not None:
            misses.append(_miss(
                "extra_line", "line", None, line_index=i,
                copy_index=ext_copy[i], description=got.description,
                fields=["description", *_LINE_FIELDS]))
            continue
        assert gold is not None and got is not None
        if got.description != gold.description:
            misses.append(_miss(
                "description_mismatch", "line", "description",
                line_index=i, copy_index=gold_copy[i],
                description=gold.description,
                gold=gold.description, observed=got.description))
        for name in _LINE_FIELDS:
            gv = getattr(gold, name)
            ov = getattr(got, name)
            if not _close(ov, gv):
                misses.append(_miss(
                    "value_mismatch", "line", name,
                    line_index=i, copy_index=gold_copy[i],
                    description=gold.description, gold=gv, observed=ov))
    for name in _SUMMARY_FIELDS:
        gv = getattr(gold_payapp, name)
        ov = getattr(ext, name)
        if not _close(ov, gv):
            misses.append(_miss(
                "summary_miss", "summary", name, gold=gv, observed=ov))
    if len(ext.lines) != len(gold_lines):
        misses.append(_miss(
            "line_count_mismatch", "form", None,
            gold=len(gold_lines), observed=len(ext.lines)))
    return misses


def miss_field_count(misses: list[dict]) -> int:
    """Scored-field misses implied by the records: one per single-field
    record, len(`fields`) per whole-line record, zero for the
    informational line-count record."""
    total = 0
    for m in misses:
        if m["category"] == "line_count_mismatch":
            continue
        total += len(m["fields"]) if m["fields"] else 1
    return total


def field_accuracy(ext: ExtractionOut, gold_payapp) -> dict:
    """Per-field hit rate vs the printed gold pay app (0.005 tolerance).

    `misses` (decision R52) is diagnostic instrumentation for future
    rows: it is derived from the same comparisons and changes none of
    the numeric scoring semantics."""
    n_fields = 0
    n_hit = 0
    gold_lines = gold_payapp.lines
    n = max(len(gold_lines), len(ext.lines))
    for i in range(n):
        gold = gold_lines[i] if i < len(gold_lines) else None
        got = ext.lines[i] if i < len(ext.lines) else None
        n_fields += 1  # description
        if gold is not None and got is not None and got.description == gold.description:
            n_hit += 1
        for name in _LINE_FIELDS:
            n_fields += 1
            if gold is not None and got is not None and _close(
                    getattr(got, name), getattr(gold, name)):
                n_hit += 1
    for name in _SUMMARY_FIELDS:
        n_fields += 1
        if _close(getattr(ext, name), getattr(gold_payapp, name)):
            n_hit += 1
    return {
        "n_fields": n_fields,
        "n_hit": n_hit,
        "accuracy": (n_hit / n_fields) if n_fields else 1.0,
        "line_count_match": len(ext.lines) == len(gold_lines),
        "misses": field_misses(ext, gold_payapp),
    }


def _numbered_field_rows(lines, fields) -> dict:
    """{(description, copy_index, field): value}. A description repeated by a
    DOUBLE_COUNT injection keys once per copy, so the k-th printed copy can
    only match the k-th gold copy (positional tiebreak)."""
    out: dict[tuple, float] = {}
    counts: dict[str, int] = {}
    for line in lines:
        copy = counts.get(line.description, 0)
        counts[line.description] = copy + 1
        for f in fields:
            out[(line.description, copy, f)] = getattr(line, f)
    return out


def field_prf(ext: ExtractionOut, gold) -> dict:
    """Field-level precision/recall/F1 as extraction benchmarks report them.

    Lines are matched by description (k-th copy to k-th copy under a
    DOUBLE_COUNT duplicate); money and percent hit within _TOL. A misread
    description unmatches the whole line: its numeric fields become both
    false positives and misses, which is how prior work scores a line it
    cannot link. Unlike `field_accuracy` this is set-based, not positional,
    so a dropped or reordered line is scored instead of cascading.
    """
    g: dict[tuple, float] = {("G702", 0, f): getattr(gold, f)
                             for f in _SUMMARY_FIELDS}
    g.update(_numbered_field_rows(gold.lines, _LINE_FIELDS))
    p: dict[tuple, float] = {}
    for f in _SUMMARY_FIELDS:
        v = getattr(ext, f, None)
        if v is not None:
            p[("G702", 0, f)] = v
    p.update(_numbered_field_rows(ext.lines, _LINE_FIELDS))
    tp = 0
    for k, v in p.items():
        if k in g and _close(float(v), float(g[k])):
            tp += 1
    prec = tp / len(p) if p else None
    rec = tp / len(g) if g else None
    f1 = (2 * prec * rec / (prec + rec)) if prec and rec else 0.0
    return {"n_gold": len(g), "n_pred": len(p), "tp": tp, "precision": prec,
            "recall": rec, "f1": f1, "form_exact": tp == len(g) == len(p)}


def exception_source(exc_type) -> str:
    if isinstance(exc_type, str):
        try:
            exc_type = ExceptionType(exc_type)
        except ValueError:
            return "image"
    return "context" if exc_type in CONTEXT_SIDE_TYPES else "image"


def summarize_extract(rows: list[dict]) -> dict:
    """Roll up extract-eval rows; label context-side catches separately."""
    from plumb_forge.score import summarize
    scores = [r["score"] for r in rows if "score" in r]
    out = summarize(scores) if scores else {}
    ctx_caught = 0
    ctx_types: set[str] = set()
    for r in rows:
        expected = set(r.get("expected_types") or [])
        oracle = set(r.get("oracle_types") or [])
        side = {t.value if hasattr(t, "value") else t for t in CONTEXT_SIDE_TYPES}
        hit = expected & oracle & side
        ctx_caught += len(hit)
        ctx_types.update(hit)
    out["context_side_caught"] = ctx_caught
    out["context_side_types"] = sorted(ctx_types)
    # R53 aggregate miss diagnostics, with event counts and scored-field
    # counts in explicitly separate units. Events count non-informational
    # diagnostic records (a whole-line miss is one event). Scored-field
    # counts weight that same whole-line record by its six `fields`, exactly
    # matching row-level miss_field_count semantics. These are failure-mode
    # counts, not performance claims; rows without diagnostics (parse
    # misses, historical rows) contribute nothing.
    event_total = 0
    scored_total = 0
    events_by_category: dict[str, int] = {}
    scored_by_category: dict[str, int] = {}
    scored_by_field: dict[str, int] = {}
    lcm = 0
    for r in rows:
        fa = r.get("field_accuracy")
        if not fa:
            continue
        for m in fa.get("misses") or []:
            cat = m.get("category")
            if cat == "line_count_mismatch":
                lcm += 1
                continue
            fields = m.get("fields") or ([m["field"]] if m.get("field") else [])
            weight = len(fields)
            event_total += 1
            scored_total += weight
            events_by_category[cat] = events_by_category.get(cat, 0) + 1
            scored_by_category[cat] = scored_by_category.get(cat, 0) + weight
            for f in fields:
                scored_by_field[f] = scored_by_field.get(f, 0) + 1
    out["field_miss_events_total"] = event_total
    out["field_miss_events_by_category"] = {
        k: events_by_category[k] for k in sorted(events_by_category)}
    out["missed_scored_fields_total"] = scored_total
    out["missed_scored_fields_by_category"] = {
        k: scored_by_category[k] for k in sorted(scored_by_category)}
    out["missed_scored_fields_by_field"] = {
        k: scored_by_field[k] for k in sorted(scored_by_field)}
    out["line_count_mismatches"] = lcm
    return out
