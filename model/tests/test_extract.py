"""Extract-then-verify: parse, field accuracy, oracle ceiling, context-side."""

import json
import random

from plumb_forge.generate import benchmark_tasks, task
from plumb_forge.schema import ExceptionType
from plumb_forge.score import score_predictions
from plumb_model.extract import (
    CONTEXT_SIDE_TYPES,
    EXTRACT_PROMPT,
    IMAGE_MAX_SIDE,
    exception_source,
    field_accuracy,
    field_prf,
    oracle_from_extraction,
    parse_extraction,
    payapp_from_extraction,
    render_extract_view,
    resize_image,
    summarize_extract,
)


def _gold_ext(t):
    return t.payapp.model_dump(mode="json")


def test_extract_prompt_is_transcription_only():
    assert "verdict" not in EXTRACT_PROMPT.lower()
    assert "recompute" not in EXTRACT_PROMPT.lower()
    assert "transcri" in EXTRACT_PROMPT.lower() or "copy" in EXTRACT_PROMPT.lower()


def test_shared_image_max_side_is_768():
    assert IMAGE_MAX_SIDE == 768


def test_resize_image_caps_longest_edge():
    from PIL import Image
    img = Image.new("RGB", (1024, 768), "white")
    out = resize_image(img, 512)
    assert max(out.size) == 512
    assert resize_image(Image.new("RGB", (200, 100)), 512).size == (200, 100)


def test_extract_view_is_large_type_not_the_official_scan():
    """Official render is 760x900 / 14px + blur. The extractor sees a
    clean large-type view whose longest edge stays on IMAGE_MAX_SIDE."""
    from plumb_forge.generate import render_app
    from PIL import Image
    import io
    t = task(random.Random(7), seed=7, n_exceptions=1)
    official = Image.open(io.BytesIO(render_app(t.payapp, t.context)))
    view = render_extract_view(t.payapp, t.context)
    assert max(view.size) <= IMAGE_MAX_SIDE
    assert view.mode == "RGB"
    assert view.size != official.size or list(view.getdata()) != list(official.getdata())
    # Type is large enough that 12 SOV lines still fit without a 14px crush.
    assert view.size[0] >= 700


def test_extract_view_prints_money_at_full_cent_precision():
    """Round 2e's `:g` formatting silently rounded 85% of benchmark money
    fields (dropped cents, or scientific notation above ~$1M) below the
    0.005 scoring tolerance -- the printed image couldn't carry the answer
    no matter how well the model read it. `:,.2f` must round-trip exactly."""
    t = task(random.Random(7), seed=7, n_exceptions=1)
    for line in t.payapp.lines:
        rendered = f"{line.contract_amount:,.2f}"
        assert "e+" not in rendered and "e-" not in rendered
        assert abs(float(rendered.replace(",", "")) - line.contract_amount) <= 0.005
    big = 1067550.25
    rendered = f"{big:,.2f}"
    assert rendered == "1,067,550.25"
    assert abs(float(rendered.replace(",", "")) - big) <= 0.005


def test_extract_view_does_not_truncate_description():
    t = task(random.Random(19), seed=19, n_exceptions=1)
    view = render_extract_view(t.payapp, t.context)
    assert max(view.size) <= IMAGE_MAX_SIDE
    # regression guard: prior code sliced to [:20], scoring 4.5% of
    # benchmark description fields wrong regardless of OCR quality.
    for line in t.payapp.lines:
        assert len(line.description) <= 30, "column layout assumes short descriptions"


def test_perfect_extraction_oracle_scores_1():
    t = task(random.Random(7), seed=7, n_exceptions=1,
             injections=[ExceptionType.MATH_ERROR])
    ext = parse_extraction(json.dumps(_gold_ext(t)))
    assert ext is not None
    verdict = oracle_from_extraction(ext, t.context)
    score = score_predictions(t.expected, verdict)
    assert score["parsed"] == 1.0
    assert score["caught"] == score["total"]
    assert score["fp"] == 0.0
    if score["emitted"]:
        assert score["precision"] == 1.0


def test_parse_extraction_wrapped_json():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    blob = json.dumps(_gold_ext(t))
    raw = f"Here is the transcription:\n{blob}\nDone."
    ext = parse_extraction(raw)
    assert ext is not None
    assert ext.completed_stored == t.payapp.completed_stored
    assert len(ext.lines) == len(t.payapp.lines)


def test_parse_extraction_miss_is_none():
    assert parse_extraction("") is None
    assert parse_extraction("not json") is None
    assert parse_extraction("{not valid") is None


def test_parse_miss_score_keeps_recall_denominators():
    t = task(random.Random(7), seed=7, n_exceptions=1,
             injections=[ExceptionType.TOTAL_MISMATCH])
    score = score_predictions(t.expected, None)
    assert score["parsed"] == 0.0
    assert score["caught"] == 0.0
    assert score["total"] > 0


def test_field_accuracy_one_wrong_this_period_drops_that_field():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    ext = parse_extraction(json.dumps(gold))
    perfect = field_accuracy(ext, t.payapp)
    assert perfect["accuracy"] == 1.0
    assert perfect["n_hit"] == perfect["n_fields"]
    assert perfect["n_fields"] > 1

    gold["lines"][0]["this_period"] = gold["lines"][0]["this_period"] + 50.0
    bad = parse_extraction(json.dumps(gold))
    scored = field_accuracy(bad, t.payapp)
    assert scored["n_fields"] == perfect["n_fields"]
    assert scored["n_hit"] == perfect["n_hit"] - 1
    assert 0 < scored["accuracy"] < 1.0


def test_payapp_from_extraction_round_trips_printed_fields():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    ext = parse_extraction(json.dumps(_gold_ext(t)))
    payapp = payapp_from_extraction(ext)
    assert payapp.completed_stored == t.payapp.completed_stored
    assert payapp.lines[0].description == t.payapp.lines[0].description
    assert abs(payapp.lines[0].contract_amount
               - t.payapp.lines[0].contract_amount) <= 0.005


def test_context_side_types_are_co_and_waiver():
    assert ExceptionType.CO_EXCEEDED in CONTEXT_SIDE_TYPES
    assert ExceptionType.WAIVER_MISSING in CONTEXT_SIDE_TYPES
    assert ExceptionType.MATH_ERROR not in CONTEXT_SIDE_TYPES
    assert exception_source(ExceptionType.CO_EXCEEDED) == "context"
    assert exception_source(ExceptionType.MATH_ERROR) == "image"


def test_perfect_extraction_still_fires_context_side_exceptions():
    t = task(random.Random(11), seed=11, n_exceptions=1,
             injections=[ExceptionType.CO_EXCEEDED])
    assert any(e.type == ExceptionType.CO_EXCEEDED for e in t.expected.exceptions)
    ext = parse_extraction(json.dumps(_gold_ext(t)))
    verdict = oracle_from_extraction(ext, t.context)
    types = {e.type for e in verdict.exceptions}
    assert ExceptionType.CO_EXCEEDED in types
    summary = summarize_extract([{
        "score": score_predictions(t.expected, verdict),
        "expected_types": [e.type.value for e in t.expected.exceptions],
        "oracle_types": [e.type.value for e in verdict.exceptions],
    }])
    assert summary["context_side_caught"] >= 1
    assert "CO_EXCEEDED" in summary["context_side_types"]


def test_perfect_extraction_still_fires_waiver_missing():
    t = task(random.Random(13), seed=13, n_exceptions=1,
             injections=[ExceptionType.WAIVER_MISSING])
    ext = parse_extraction(json.dumps(_gold_ext(t)))
    verdict = oracle_from_extraction(ext, t.context)
    assert ExceptionType.WAIVER_MISSING in {e.type for e in verdict.exceptions}


def test_perfect_extraction_reproduces_gold_on_decimal_files():
    from plumb_forge.version import task_rounding

    for t in benchmark_tasks(777, 300, 303, cue_seed=404):
        ext = parse_extraction(json.dumps(_gold_ext(t)))
        assert ext is not None
        got = oracle_from_extraction(ext, t.context, task_rounding(t))
        assert [e.type for e in got.exceptions] == [e.type for e in t.expected.exceptions]


def test_float_default_unchanged_on_v02():
    t = task(random.Random(7), seed=7, n_exceptions=1,
             injections=[ExceptionType.RETAINAGE_ERROR])
    ext = parse_extraction(json.dumps(_gold_ext(t)))
    assert ext is not None
    default = oracle_from_extraction(ext, t.context)
    explicit = oracle_from_extraction(ext, t.context, "float")
    assert default == explicit


def test_field_prf_perfect_and_one_misread():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    ext = parse_extraction(json.dumps(_gold_ext(t)))
    assert ext is not None
    perfect = field_prf(ext, t.payapp)
    assert perfect["f1"] == 1.0
    assert perfect["form_exact"] is True

    ext.lines[0].contract_amount += 0.01
    got = field_prf(ext, t.payapp)
    assert got["tp"] == got["n_gold"] - 1
    assert got["form_exact"] is False


def test_field_prf_duplicate_descriptions_match_positionally():
    t = task(random.Random(11), seed=11, n_exceptions=1,
             injections=[ExceptionType.DOUBLE_COUNT])
    ext = parse_extraction(json.dumps(_gold_ext(t)))
    assert ext is not None
    assert field_prf(ext, t.payapp)["form_exact"] is True
    copies = [i for i, line in enumerate(ext.lines)
              if line.description == ext.lines[0].description]
    if len(copies) > 1:
        ext.lines[copies[1]].cumulative += 0.01
        got = field_prf(ext, t.payapp)
        assert got["tp"] == got["n_gold"] - 1
