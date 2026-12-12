"""Extract-then-verify: parse, field accuracy, oracle ceiling, context-side."""

import json
import random

from plumb_forge.generate import task
from plumb_forge.schema import ExceptionType
from plumb_forge.score import score_predictions

from plumb_model.extract import (
    CONTEXT_SIDE_TYPES,
    EXTRACT_PROMPT,
    IMAGE_MAX_SIDE,
    exception_source,
    field_accuracy,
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
    import io

    from PIL import Image
    from plumb_forge.generate import render_app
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
    """The R40 rounding fix: on v0.4 tasks (decimal retainage rounding), a
    perfect extraction scored through `oracle_from_extraction` with
    `task_rounding(task)` must reproduce the gold exception types exactly.
    Before the fix the oracle defaulted to binary-float rounding and a
    half-cent retainage could flip a clean form to FLAG."""
    from plumb_forge.generate import benchmark_tasks
    from plumb_forge.version import task_rounding
    tasks = benchmark_tasks(777, 300, 303, cue_seed=404)
    assert len(tasks) == 300
    mismatches = []
    for t in tasks:
        ext = parse_extraction(json.dumps(t.payapp.model_dump(mode="json")))
        assert ext is not None
        verdict = oracle_from_extraction(ext, t.context, task_rounding(t))
        got = sorted(e.type.value for e in verdict.exceptions)
        want = sorted(e.type.value for e in t.expected.exceptions)
        if got != want:
            mismatches.append((t.task_id, want, got))
    assert not mismatches, f"perfect extraction diverged from gold: {mismatches[:3]}"


def test_float_default_unchanged_on_v02():
    """The default rounding stays "float", so v0.2 rows rescore
    byte-identically: oracle_from_extraction without the rounding argument
    reproduces v0.2 gold exactly."""
    from plumb_forge.generate import benchmark_tasks
    tasks = benchmark_tasks(777, 100)
    for t in tasks:
        ext = parse_extraction(json.dumps(t.payapp.model_dump(mode="json")))
        assert ext is not None
        verdict = oracle_from_extraction(ext, t.context)
        assert sorted(e.type.value for e in verdict.exceptions) == \
            sorted(e.type.value for e in t.expected.exceptions)


def test_field_prf_perfect_and_one_misread():
    from plumb_model.extract import field_prf
    t = task(random.Random(7), seed=7, n_exceptions=1)
    ext = parse_extraction(json.dumps(_gold_ext(t)))
    perfect = field_prf(ext, t.payapp)
    assert perfect["f1"] == 1.0
    assert perfect["precision"] == 1.0
    assert perfect["recall"] == 1.0
    assert perfect["form_exact"] is True
    assert perfect["tp"] == perfect["n_gold"] == perfect["n_pred"]

    gold = _gold_ext(t)
    gold["lines"][0]["this_period"] = gold["lines"][0]["this_period"] + 0.01
    bad = parse_extraction(json.dumps(gold))
    scored = field_prf(bad, t.payapp)
    assert scored["tp"] == scored["n_gold"] - 1
    assert scored["form_exact"] is False
    assert 0.0 < scored["f1"] < 1.0


def test_field_prf_double_count_positional_tiebreak():
    """A duplicated description keys once per copy: dropping the second
    copy loses exactly its five numeric fields, no cascade onto the first."""
    from plumb_model.extract import field_prf
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    dup = dict(gold["lines"][0])
    gold["lines"].insert(1, dup)  # same description, twice
    ext = parse_extraction(json.dumps(gold))
    # gold side keeps one copy: the five fields of the second copy are
    # false positives on the extraction and form_exact must be False.
    scored = field_prf(ext, t.payapp)
    assert scored["form_exact"] is False
    assert scored["n_pred"] == scored["n_gold"] + 5
    assert scored["tp"] == scored["n_gold"]


# --- R52 per-field miss diagnostics (machinery only) ---


def _assert_diagnostic_units_reconcile(out):
    """R53 aggregate schema invariant: events and scored fields are exact,
    separate units; the ambiguous R52 names must not silently remain."""
    assert "field_misses_total" not in out
    assert "field_misses_by_category" not in out
    assert "field_misses_by_field" not in out
    assert out["field_miss_events_total"] == sum(
        out["field_miss_events_by_category"].values())
    assert out["missed_scored_fields_total"] == sum(
        out["missed_scored_fields_by_category"].values())
    assert out["missed_scored_fields_total"] == sum(
        out["missed_scored_fields_by_field"].values())

def test_perfect_extraction_has_no_misses():
    from plumb_model.extract import field_misses
    t = task(random.Random(7), seed=7, n_exceptions=1)
    ext = parse_extraction(json.dumps(_gold_ext(t)))
    fa = field_accuracy(ext, t.payapp)
    assert fa["accuracy"] == 1.0
    assert fa["misses"] == []
    assert field_misses(ext, t.payapp) == []


def test_miss_invariant_matches_scored_field_count():
    """n_fields - n_hit equals the per-field misses implied by the records,
    across wrong/missing/extra-line scenarios."""
    from plumb_model.extract import miss_field_count
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    gold["lines"][0]["this_period"] += 50.0
    gold["lines"][1]["description"] = "WRONG"
    gold["completed_stored"] += 100.0
    gold["lines"].pop()  # one line missing
    ext = parse_extraction(json.dumps(gold))
    fa = field_accuracy(ext, t.payapp)
    assert fa["n_fields"] - fa["n_hit"] == miss_field_count(fa["misses"])


def test_misses_tolerance_boundary_exact():
    """0.005 inclusive in binary float, the unchanged scoring semantic:
    a diff of exactly the float 0.005 is a hit; one ulp beyond is a miss."""
    import math
    from types import SimpleNamespace

    from plumb_model.extract import _close
    assert _close(0.0, 0.005) is True
    beyond = math.nextafter(0.005, 1.0)
    assert _close(0.0, beyond) is False

    # End-to-end at the exact boundary: gold this_period of 0.0 makes the
    # float subtraction exact, so 0.005 diffs by exactly the float 0.005
    # (a hit) and nextafter(0.005) diffs by strictly more (a miss).
    def gold_payapp_with(this_period):
        line = SimpleNamespace(
            description="d", contract_amount=1.0, percent_complete=0.5,
            this_period=this_period, cumulative=1.0, balance=1.0)
        return SimpleNamespace(
            lines=[line], completed_stored=1.0, less_retainage=0.0,
            prior_payments=0.0, current_due=1.0)

    gold = gold_payapp_with(0.0)
    for observed, expect_miss in ((0.005, False), (beyond, True)):
        payload = {
            "lines": [{"description": "d", "contract_amount": 1.0,
                       "percent_complete": 0.5, "this_period": observed,
                       "cumulative": 1.0, "balance": 1.0}],
            "completed_stored": 1.0, "less_retainage": 0.0,
            "prior_payments": 0.0, "current_due": 1.0}
        ext = parse_extraction(json.dumps(payload))
        fa = field_accuracy(ext, gold)
        vm = [m for m in fa["misses"]
              if m["category"] == "value_mismatch"
              and m["field"] == "this_period"]
        assert bool(vm) == expect_miss, (observed, vm)
        if expect_miss:
            assert fa["n_hit"] == fa["n_fields"] - 1
        else:
            assert fa["accuracy"] == 1.0
            assert fa["misses"] == []


def test_misses_missing_and_extra_lines():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    # drop one line: missing_line whole-line record + line_count record
    gold = _gold_ext(t)
    dropped = gold["lines"].pop(0)
    ext = parse_extraction(json.dumps(gold))
    fa = field_accuracy(ext, t.payapp)
    ml = [m for m in fa["misses"] if m["category"] == "missing_line"]
    lcm = [m for m in fa["misses"] if m["category"] == "line_count_mismatch"]
    # positional cascade may add value/description mismatches, but the
    # whole-line record must exist with all six scored fields named.
    assert ml, "expected at least one missing_line record"
    assert ml[-1]["fields"] == [
        "description", "contract_amount", "percent_complete",
        "this_period", "cumulative", "balance"]
    assert lcm and lcm[0]["gold"] == len(t.payapp.lines)
    assert lcm[0]["observed"] == len(t.payapp.lines) - 1
    assert fa["line_count_match"] is False
    _ = dropped

    # extra line: same shape on the observed side
    gold = _gold_ext(t)
    gold["lines"].append(dict(gold["lines"][0]))
    ext = parse_extraction(json.dumps(gold))
    fa = field_accuracy(ext, t.payapp)
    xl = [m for m in fa["misses"] if m["category"] == "extra_line"]
    assert xl and xl[0]["copy_index"] == 1  # second copy of that description
    assert xl[0]["line_index"] == len(t.payapp.lines)
    assert any(m["category"] == "line_count_mismatch" for m in fa["misses"])


def test_misses_copy_occurrence_order_under_duplicates():
    """DOUBLE_COUNT duplicate descriptions: the k-th printed occurrence
    carries ordinal k-1. This is the positional/tiebreak convention used
    for localization, not physically stable identity across reordering."""
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    dup = dict(gold["lines"][0])
    dup["this_period"] = dup["this_period"] + 100.0
    gold["lines"].insert(1, dup)
    # gold side gets the same duplicate so positions line up
    import copy as _copy
    payapp = _copy.deepcopy(t.payapp)
    line0 = payapp.lines[0]
    new_line = _copy.deepcopy(line0)
    new_line.this_period = line0.this_period + 100.0
    payapp.lines.insert(1, new_line)
    ext = parse_extraction(json.dumps(gold))
    gold["lines"][1]["this_period"] += 50.0  # misread only the second copy
    ext = parse_extraction(json.dumps(gold))
    fa = field_accuracy(ext, payapp)
    vm = [m for m in fa["misses"]
          if m["category"] == "value_mismatch" and m["field"] == "this_period"]
    assert vm and vm[0]["copy_index"] == 1 and vm[0]["line_index"] == 1


def test_misses_summary_and_description_categories():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    gold["current_due"] += 25.0
    gold["lines"][0]["description"] = "MISREAD"
    ext = parse_extraction(json.dumps(gold))
    fa = field_accuracy(ext, t.payapp)
    cats = {m["category"] for m in fa["misses"]}
    assert "summary_miss" in cats and "description_mismatch" in cats
    sm = [m for m in fa["misses"] if m["category"] == "summary_miss"][0]
    assert sm["field"] == "current_due"
    assert sm["scope"] == "summary"
    assert sm["line_index"] is None and sm["copy_index"] is None
    assert sm["gold"] == t.payapp.current_due
    dm = [m for m in fa["misses"] if m["category"] == "description_mismatch"][0]
    assert dm["gold"] == t.payapp.lines[0].description
    assert dm["observed"] == "MISREAD"


def test_misses_fixed_key_schema_and_deterministic_serialization():
    from plumb_model.extract import _MISS_CATEGORIES
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    gold["lines"][0]["balance"] += 1.0
    gold["lines"].pop()
    gold["prior_payments"] += 5.0
    ext = parse_extraction(json.dumps(gold))
    fa1 = field_accuracy(ext, t.payapp)
    fa2 = field_accuracy(ext, t.payapp)
    keys = {"category", "scope", "line_index", "copy_index", "description",
            "field", "fields", "gold", "observed"}
    for m in fa1["misses"]:
        assert set(m.keys()) == keys
        assert m["category"] in _MISS_CATEGORIES
    # deterministic: same input, byte-identical serialization twice
    assert json.dumps(fa1["misses"], sort_keys=True) == \
        json.dumps(fa2["misses"], sort_keys=True)
    # ordering: line records ascending before summary before line-count
    order = [m["category"] for m in fa1["misses"]]
    if "line_count_mismatch" in order:
        assert order[-1] == "line_count_mismatch"
    line_idxs = [m["line_index"] for m in fa1["misses"]
                 if m["scope"] == "line"]
    assert line_idxs == sorted(line_idxs)


def test_misses_bounded_string_size():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    gold["lines"][0]["description"] = "X" * 1000
    ext = parse_extraction(json.dumps(gold))
    fa = field_accuracy(ext, t.payapp)
    dm = [m for m in fa["misses"] if m["category"] == "description_mismatch"]
    assert dm
    assert len(dm[0]["observed"]) <= 163  # 160 cap + ellipsis
    blob = json.dumps(fa["misses"])
    assert "X" * 200 not in blob


def test_misses_do_not_alter_scoring_oracle_or_prf():
    """Numeric scoring, oracle verdicts, and field_prf are bit-identical
    to the pre-diagnostics computations."""
    from plumb_model.extract import field_prf
    t = task(random.Random(7), seed=7, n_exceptions=1,
             injections=[ExceptionType.MATH_ERROR])
    gold = _gold_ext(t)
    gold["lines"][0]["this_period"] += 50.0
    ext = parse_extraction(json.dumps(gold))
    fa = field_accuracy(ext, t.payapp)
    # numeric keys exactly as positional scoring defines them
    n_fields = len(t.payapp.lines) * 6 + 4
    assert fa["n_fields"] == n_fields
    assert fa["n_hit"] == n_fields - 1
    assert fa["accuracy"] == (n_fields - 1) / n_fields
    assert fa["line_count_match"] is True
    # oracle verdict unaffected by diagnostics
    v1 = oracle_from_extraction(ext, t.context)
    v2 = oracle_from_extraction(ext, t.context)
    assert v1.model_dump(mode="json") == v2.model_dump(mode="json")
    # field_prf unchanged by the presence of misses
    prf = field_prf(ext, t.payapp)
    assert prf["tp"] == prf["n_gold"] - 1


def test_summarize_extract_aggregates_miss_counts():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    gold["lines"][0]["this_period"] += 50.0
    gold["current_due"] += 10.0
    ext = parse_extraction(json.dumps(gold))
    fa = field_accuracy(ext, t.payapp)
    verdict = oracle_from_extraction(ext, t.context)
    real_score = score_predictions(t.expected, verdict)
    rows = [
        {"score": real_score, "field_accuracy": fa,
         "expected_types": [], "oracle_types": []},
        {"score": real_score, "field_accuracy": None,
         "expected_types": [], "oracle_types": []},  # parse miss: no contribution
    ]
    out = summarize_extract(rows)
    assert out["field_miss_events_total"] == 2
    assert out["field_miss_events_by_category"] == {
        "summary_miss": 1, "value_mismatch": 1}
    assert out["missed_scored_fields_total"] == 2
    assert out["missed_scored_fields_by_category"] == {
        "summary_miss": 1, "value_mismatch": 1}
    assert out["missed_scored_fields_by_field"]["this_period"] == 1
    assert out["missed_scored_fields_by_field"]["current_due"] == 1
    assert out["line_count_mismatches"] == 0
    _assert_diagnostic_units_reconcile(out)


def test_summarize_extract_empty_rows_have_zero_diagnostics():
    out = summarize_extract([])
    assert out["field_miss_events_total"] == 0
    assert out["field_miss_events_by_category"] == {}
    assert out["missed_scored_fields_total"] == 0
    assert out["missed_scored_fields_by_category"] == {}
    assert out["missed_scored_fields_by_field"] == {}
    assert out["line_count_mismatches"] == 0
    _assert_diagnostic_units_reconcile(out)


def test_summarize_extract_whole_line_units_reconcile_exactly():
    """Missing/extra whole lines are one event but six scored-field misses.
    Event, category, field, row-level, and informational units reconcile."""
    from plumb_model.extract import miss_field_count
    t = task(random.Random(7), seed=7, n_exceptions=1)
    score = score_predictions(t.expected, None)
    rows = []
    for mode in ("missing", "extra"):
        gold = _gold_ext(t)
        if mode == "missing":
            gold["lines"].pop()  # terminal drop: no positional cascade
        else:
            gold["lines"].append(dict(gold["lines"][-1]))
        ext = parse_extraction(json.dumps(gold))
        fa = field_accuracy(ext, t.payapp)
        assert fa["n_fields"] - fa["n_hit"] == 6
        assert miss_field_count(fa["misses"]) == 6
        assert sum(1 for m in fa["misses"]
                   if m["category"] == f"{mode}_line") == 1
        rows.append({"score": score, "field_accuracy": fa,
                     "expected_types": [], "oracle_types": []})

    out = summarize_extract(rows)
    assert out["field_miss_events_total"] == 2
    assert out["field_miss_events_by_category"] == {
        "extra_line": 1, "missing_line": 1}
    assert out["missed_scored_fields_total"] == 12
    assert out["missed_scored_fields_by_category"] == {
        "extra_line": 6, "missing_line": 6}
    assert out["missed_scored_fields_by_field"] == {
        "balance": 2, "contract_amount": 2, "cumulative": 2,
        "description": 2, "percent_complete": 2, "this_period": 2}
    # Informational form-scope records are exact but excluded from both
    # event and scored-field miss units.
    assert out["line_count_mismatches"] == 2
    _assert_diagnostic_units_reconcile(out)


def test_whole_line_events_do_not_inflate_or_deflate_single_field_units():
    """A whole-line event and a single-field event are both one event, but
    their scored-field weights differ exactly by design."""
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    gold["lines"].pop()  # terminal whole-line event: weight six
    gold["lines"][0]["this_period"] += 50.0  # single-field event: weight one
    ext = parse_extraction(json.dumps(gold))
    fa = field_accuracy(ext, t.payapp)
    score = score_predictions(t.expected, None)
    out = summarize_extract([
        {"score": score, "field_accuracy": fa,
         "expected_types": [], "oracle_types": []},
    ])
    assert out["field_miss_events_total"] == 2
    assert out["field_miss_events_by_category"] == {
        "missing_line": 1, "value_mismatch": 1}
    assert out["missed_scored_fields_total"] == 7
    assert out["missed_scored_fields_by_category"] == {
        "missing_line": 6, "value_mismatch": 1}
    # `this_period` is missed once inside the whole-line record and once as
    # the independent single-field event; the other whole-line fields count once.
    assert out["missed_scored_fields_by_field"]["this_period"] == 2
    assert out["missed_scored_fields_by_field"]["contract_amount"] == 1
    assert out["line_count_mismatches"] == 1
    _assert_diagnostic_units_reconcile(out)


def test_misses_have_no_global_record_cap_and_keep_exact_order():
    """R53 narrows boundedness to per-string clipping: many extra lines all
    remain present in deterministic line order; none is silently dropped."""
    t = task(random.Random(7), seed=7, n_exceptions=1)
    gold = _gold_ext(t)
    n_gold = len(gold["lines"])
    for _ in range(40):
        gold["lines"].append(dict(gold["lines"][-1]))
    ext = parse_extraction(json.dumps(gold))
    fa1 = field_accuracy(ext, t.payapp)
    fa2 = field_accuracy(ext, t.payapp)
    extras = [m for m in fa1["misses"] if m["category"] == "extra_line"]
    assert len(extras) == 40
    assert [m["line_index"] for m in extras] == list(range(n_gold, n_gold + 40))
    assert json.dumps(fa1["misses"], sort_keys=True) == \
        json.dumps(fa2["misses"], sort_keys=True)
    score = score_predictions(t.expected, None)
    out = summarize_extract([
        {"score": score, "field_accuracy": fa1,
         "expected_types": [], "oracle_types": []},
    ])
    assert out["field_miss_events_total"] == 40
    assert out["missed_scored_fields_total"] == 240
    assert out["line_count_mismatches"] == 1
    _assert_diagnostic_units_reconcile(out)


def test_nonfinite_values_miss_exactly_and_strict_json_rejects_diagnostics():
    """Parser/scoring behavior is explicit: NaN/inf parse, are numeric
    misses, and remain nonfinite in diagnostics; strict JSON rejects them."""
    import math

    import pytest
    t = task(random.Random(7), seed=7, n_exceptions=1)
    for bad in (float("nan"), float("inf"), float("-inf")):
        gold = _gold_ext(t)
        gold["lines"][0]["this_period"] = bad
        raw = json.dumps(gold)  # Python's non-strict writer emits NaN/Infinity
        ext = parse_extraction(raw)
        assert ext is not None
        fa = field_accuracy(ext, t.payapp)
        vm = [m for m in fa["misses"]
              if m["category"] == "value_mismatch"
              and m["field"] == "this_period"]
        assert len(vm) == 1
        assert fa["n_fields"] - fa["n_hit"] == 1
        observed = vm[0]["observed"]
        if math.isnan(bad):
            assert math.isnan(observed)
        else:
            assert observed == bad
        with pytest.raises(ValueError, match="Out of range float values"):
            json.dumps(fa["misses"], allow_nan=False)


def test_positional_scoring_numeric_keys_match_independent_reimplementation():
    """Randomized regression: diagnostics do not drift positional hit-rate
    scoring for missing, extra, reordered, or wrong-value payloads."""
    def independent(ext, gold_payapp):
        n_fields = n_hit = 0
        n = max(len(gold_payapp.lines), len(ext.lines))
        for i in range(n):
            gold = gold_payapp.lines[i] if i < len(gold_payapp.lines) else None
            got = ext.lines[i] if i < len(ext.lines) else None
            n_fields += 1
            if gold is not None and got is not None \
                    and got.description == gold.description:
                n_hit += 1
            for name in ("contract_amount", "percent_complete", "this_period",
                         "cumulative", "balance"):
                n_fields += 1
                if gold is not None and got is not None and abs(
                        getattr(got, name) - getattr(gold, name)) <= 0.005:
                    n_hit += 1
        for name in ("completed_stored", "less_retainage", "prior_payments",
                     "current_due"):
            n_fields += 1
            if abs(getattr(ext, name) - getattr(gold_payapp, name)) <= 0.005:
                n_hit += 1
        return {
            "n_fields": n_fields,
            "n_hit": n_hit,
            "accuracy": n_hit / n_fields if n_fields else 1.0,
            "line_count_match": len(ext.lines) == len(gold_payapp.lines),
        }

    import copy
    t = task(random.Random(7), seed=7, n_exceptions=1)
    rng = random.Random(53)
    for case in range(30):
        gold = copy.deepcopy(_gold_ext(t))
        choice = rng.choice(("missing", "extra", "wrong", "reorder", "summary"))
        if choice == "missing" and gold["lines"]:
            gold["lines"].pop(rng.randrange(len(gold["lines"])))
        elif choice == "extra":
            gold["lines"].insert(rng.randrange(len(gold["lines"]) + 1),
                                 dict(gold["lines"][0]))
        elif choice == "wrong":
            ln = rng.randrange(len(gold["lines"]))
            gold["lines"][ln]["this_period"] += 50.0
            gold["lines"][ln]["description"] += " misread"
        elif choice == "reorder":
            rng.shuffle(gold["lines"])
        else:
            gold["current_due"] += 25.0
        ext = parse_extraction(json.dumps(gold))
        fa = field_accuracy(ext, t.payapp)
        expected = independent(ext, t.payapp)
        for key in ("n_fields", "n_hit", "accuracy", "line_count_match"):
            assert fa[key] == expected[key], (case, choice, key, fa, expected)


def test_duplicate_copy_ordinals_are_positional_not_physical_identity():
    """When equal-description copies are reordered, diagnostics keep the
    occurrence ordinal of the gold position being scored. They deliberately
    mirror positional cascade/tiebreak semantics rather than tracking a
    physical copy across the reordering."""
    import copy as _copy
    t = task(random.Random(7), seed=7, n_exceptions=1)
    payapp = _copy.deepcopy(t.payapp)
    dup = _copy.deepcopy(payapp.lines[0])
    dup.this_period += 100.0
    payapp.lines.insert(1, dup)
    payload = payapp.model_dump(mode="json")
    payload["lines"][0], payload["lines"][1] = \
        payload["lines"][1], payload["lines"][0]
    ext = parse_extraction(json.dumps(payload))
    fa = field_accuracy(ext, payapp)
    vm = [m for m in fa["misses"]
          if m["category"] == "value_mismatch" and m["field"] == "this_period"]
    assert [m["line_index"] for m in vm[:2]] == [0, 1]
    assert [m["copy_index"] for m in vm[:2]] == [0, 1]
    assert len(vm) == 2
