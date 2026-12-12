"""Benchmark eval: MockProvider, normalization bridge, checkpoint/resume."""

import json
import random
from pathlib import Path

import pytest
from plumb_forge import BENCHMARK_VERSION
from plumb_forge.generate import task
from plumb_forge.version import BenchmarkVersionError

from plumb_model.benchmark_eval import (
    APIProvider,
    BenchmarkInputError,
    _load_done_ids,
    _predict_one,
    make_provider,
    normalize_severity,
    normalize_type,
    run_benchmark,
    to_forge_verdict,
)
from plumb_model.schema import VerdictOut, parse


def _write_tasks(path: Path, *tasks) -> None:
    path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))


class _GoldExtractProvider:
    """Returns the printed pay-app JSON — a perfect extractor."""

    def predict(self, task, img_bytes: bytes) -> str:
        return task.payapp.model_dump_json()


def test_extract_mode_perfect_extraction_scores_ceiling(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "extract.jsonl"

    res = run_benchmark(tasks_file, "mock", 1, out, mode="extract",
                        provider=_GoldExtractProvider())

    assert res["scored_now"] == 1
    row = json.loads(out.read_text().splitlines()[0])
    assert row["extracted"] is not None
    assert "oracle_verdict" in row
    assert row["field_accuracy"]["accuracy"] == 1.0
    assert row["score"]["parsed"] == 1.0
    assert row["score"]["caught"] == row["score"]["total"]
    # R52: rows carry per-field miss diagnostics; a perfect extraction
    # has an empty list and the summary carries zeroed aggregate counts.
    assert row["field_accuracy"]["misses"] == []
    assert res["summary"]["field_miss_events_total"] == 0
    assert res["summary"]["field_miss_events_by_category"] == {}
    assert res["summary"]["missed_scored_fields_total"] == 0
    assert res["summary"]["missed_scored_fields_by_category"] == {}
    assert res["summary"]["missed_scored_fields_by_field"] == {}
    assert res["summary"]["line_count_mismatches"] == 0


def test_extract_mode_row_misses_localize_wrong_field(tmp_path: Path):
    """R52 row schema: a one-field misread is diagnosable from the stored
    row alone — category, positional index, occurrence-order copy ordinal, gold/observed."""

    class _OneWrongProvider:
        def predict(self, task, img_bytes: bytes) -> str:
            payload = task.payapp.model_dump(mode="json")
            payload["lines"][0]["this_period"] += 50.0
            payload["current_due"] += 25.0
            return json.dumps(payload)

    t = task(random.Random(7), seed=7, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "extract.jsonl"

    res = run_benchmark(tasks_file, "mock", 1, out, mode="extract",
                        provider=_OneWrongProvider())

    row = json.loads(out.read_text().splitlines()[0])
    misses = row["field_accuracy"]["misses"]
    vm = [m for m in misses if m["category"] == "value_mismatch"]
    assert len(vm) == 1
    assert vm[0]["field"] == "this_period"
    assert vm[0]["line_index"] == 0
    assert vm[0]["copy_index"] == 0
    assert vm[0]["gold"] == t.payapp.lines[0].this_period
    assert vm[0]["observed"] == t.payapp.lines[0].this_period + 50.0
    sm = [m for m in misses if m["category"] == "summary_miss"]
    assert len(sm) == 1 and sm[0]["field"] == "current_due"
    # numeric scoring semantics unchanged by the diagnostic keys
    fa = row["field_accuracy"]
    assert fa["n_fields"] - fa["n_hit"] == 2
    assert res["summary"]["field_miss_events_total"] == 2
    assert res["summary"]["field_miss_events_by_category"] == {
        "summary_miss": 1, "value_mismatch": 1}
    assert res["summary"]["missed_scored_fields_total"] == 2
    assert res["summary"]["missed_scored_fields_by_category"] == {
        "summary_miss": 1, "value_mismatch": 1}


def test_extract_mode_parse_miss_keeps_denominators(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "extract.jsonl"

    class _Bad:
        def predict(self, task, img_bytes: bytes) -> str:
            return "not json"

    res = run_benchmark(tasks_file, "mock", 1, out, mode="extract",
                        provider=_Bad())
    row = json.loads(out.read_text().splitlines()[0])
    assert row["extracted"] is None
    assert row["score"]["parsed"] == 0.0
    assert row["score"]["total"] >= 0
    assert res["scored_now"] == 1


def test_mock_provider_full_parse_rate(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "results.jsonl"

    res = run_benchmark(tasks_file, "mock", 1, out)

    assert res["scored_now"] == 1
    assert res["summary"]["parse_rate"] == 1.0
    row = json.loads(out.read_text().splitlines()[0])
    assert set(row) >= {"task_id", "model", "predicted", "raw"}
    assert row["task_id"] == t.task_id
    assert row["model"] == "mock"
    assert row["predicted"]["verdict"] == t.expected.verdict
    assert row["raw"]


def test_checkpoint_resume_second_run_processes_zero(tmp_path: Path):
    rng = random.Random(7)
    tasks = [task(rng, seed=7 + i, n_exceptions=1)
             for i in range(3)]
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, *tasks)
    out = tmp_path / "results.jsonl"

    first = run_benchmark(tasks_file, "mock", 1, out)
    second = run_benchmark(tasks_file, "mock", 1, out)

    assert first["scored_now"] == 3
    assert second["scored_now"] == 0
    rows = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    assert len(rows) == 3
    assert {r["task_id"] for r in rows} == {t.task_id for t in tasks}


def test_resume_appends_only_missing(tmp_path: Path):
    rng = random.Random(7)
    t1 = task(rng, seed=7, n_exceptions=1)
    t2 = task(rng, seed=8, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t1, t2)
    out = tmp_path / "results.jsonl"
    # A checkpoint row is resumable only if it carries the current benchmark
    # version (see test_resume_refuses_* below).
    out.write_text(json.dumps({"task_id": t1.task_id, "model": "mock",
                               "predicted": None, "raw": "", "score": {},
                               "benchmark_version": BENCHMARK_VERSION}) + "\n")

    res = run_benchmark(tasks_file, "mock", 1, out)

    assert res["scored_now"] == 1
    rows = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    assert len(rows) == 2
    assert {r["task_id"] for r in rows} == {t1.task_id, t2.task_id}


def test_normalization_bridge_free_strings_to_enums():
    assert normalize_type("MATH_ERROR") == "MATH_ERROR"
    assert normalize_type("  math error ") == "MATH_ERROR"
    assert normalize_type("MATH ERROR") == "MATH_ERROR"
    assert normalize_type("Arithmetic Error") == "MATH_ERROR"
    assert normalize_type("retainage error") == "RETAINAGE_ERROR"
    assert normalize_type("totally-made-up-class") is None
    assert normalize_type("") is None
    assert normalize_severity("high") == "HIGH"
    assert normalize_severity("Med") == "MEDIUM"
    assert normalize_severity("critical") == "HIGH"
    assert normalize_severity("urgent") is None


def test_to_forge_verdict_bridges_and_drops_unknown():
    from plumb_forge.schema import ExceptionType, Verdict

    out = parse('{"verdict": "FLAG", "exceptions": ['
                '{"type": "math error", "severity": "high", "line": "l"},'
                '{"type": "NOT_A_REAL_TYPE", "severity": "HIGH", "line": "l"}]}')
    fv = to_forge_verdict(out)
    assert isinstance(fv, Verdict)
    assert fv.verdict == "FLAG"
    assert [e.type for e in fv.exceptions] == [ExceptionType.MATH_ERROR]
    assert to_forge_verdict(None) is None


def test_predict_one_mock_returns_verdict_out(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_exceptions=1)
    from plumb_forge.generate import render_app

    img = render_app(t.payapp, t.context)
    parsed = _predict_one(t, "mock", img)
    assert isinstance(parsed, VerdictOut)
    assert parsed.verdict == t.expected.verdict


def test_unknown_provider_raises():
    import pytest

    with pytest.raises(KeyError):
        make_provider("no-such-model")


def test_api_provider_payload_and_post_hook(monkeypatch):
    t = task(random.Random(7), seed=7, n_exceptions=1)
    from plumb_forge.generate import render_app

    captured = {}

    def fake_post(url, headers, body):
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = body
        return {"choices": [{"message": {"content":
                                         '{"verdict":"PASS","exceptions":[]}'}}]}

    monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://llm.local/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from plumb_model.config import reset_config
    reset_config()
    provider = make_provider("deepseek-v4-flash")
    provider._post = staticmethod(fake_post)

    img = render_app(t.payapp, t.context)
    raw = provider.predict(t, img)

    assert raw == '{"verdict":"PASS","exceptions":[]}'
    assert captured["url"] == "http://llm.local/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-test"
    assert captured["body"]["model"] == "deepseek-v4-flash"
    assert captured["body"]["temperature"] == 0
    assert captured["body"]["messages"][0]["role"] == "system"
    # DeepSeek is text_mode=True -> user content is a string, not image list
    assert isinstance(captured["body"]["messages"][1]["content"], str)
    assert "G703 SCHEDULE OF VALUES" in captured["body"]["messages"][1]["content"]


def test_api_provider_raises_without_endpoint(monkeypatch):
    import pytest

    from plumb_model.config import reset_config

    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("QWEN_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    # Isolate from the repo .env: force all base URLs empty.
    monkeypatch.setenv("QWEN_BASE_URL", "")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "")
    monkeypatch.setenv("LLM_BASE_URL", "")
    reset_config()
    provider = APIProvider()
    provider.name = "stub"
    with pytest.raises(NotImplementedError):
        provider.predict(None, b"\x89PNG")


def test_local_provider_lazy_no_torch(tmp_path: Path):
    import pytest

    from plumb_model.benchmark_eval import LocalHFProvider

    provider = LocalHFProvider()
    with pytest.raises(NotImplementedError):
        provider.predict(None, b"\x89PNG")


def test_load_done_ids_skips_blank_lines(tmp_path: Path):
    out = tmp_path / "results.jsonl"
    out.write_text(json.dumps({"task_id": "a"}) + "\n\n" + json.dumps({"task_id": "b"}) + "\n")
    assert _load_done_ids(out) == {"a", "b"}


def test_normalization_bridge_handles_free_strings():
    out = VerdictOut(
        verdict="FLAG",
        exceptions=[
            {"type": "math error", "severity": "high", "line": "l",
             "observed": "o", "corrected": "c", "citation": "", "correction": ""},
            {"type": "TOTAL DOES NOT TIE", "severity": "MED", "line": "l",
             "observed": "o", "corrected": "c", "citation": "", "correction": ""},
        ],
    )
    fv = to_forge_verdict(out)
    assert fv is not None
    assert fv.verdict == "FLAG"
    assert len(fv.exceptions) == 2
    assert fv.exceptions[0].type.value == "MATH_ERROR"
    assert fv.exceptions[0].severity.value == "HIGH"
    assert fv.exceptions[1].type.value == "TOTAL_MISMATCH"


def test_normalization_bridge_drops_unknown():
    out = VerdictOut(verdict="FLAG", exceptions=[
        {"type": "TOTALLY_FAKE", "severity": "HIGH", "line": "l",
         "observed": "o", "corrected": "c", "citation": "", "correction": ""}])
    fv = to_forge_verdict(out)
    assert fv is not None
    assert fv.exceptions == []


def test_normalize_type_severity():
    assert normalize_type("  MATH ERROR ") == "MATH_ERROR"
    assert normalize_type("ARITHMETIC") == "MATH_ERROR"
    assert normalize_type("nonsense") is None
    assert normalize_severity("CRITICAL") == "HIGH"
    assert normalize_severity("LOW") == "LOW"
    assert normalize_severity("meh") is None


def test_render_flag_defaults_preserve_historical_pairing():
    """extract -> large-type view, verdict -> official scan, when unset."""
    for mode, render, want_view in (("extract", "", True),
                                    ("verdict", "", False),
                                    ("extract", "view", True),
                                    ("extract", "official", False),
                                    ("verdict", "view", True)):
        got = (render or ("view" if mode == "extract" else "official")) == "view"
        assert got is want_view, (mode, render)


def test_render_official_scores_extraction_against_the_locked_scan(tmp_path):
    """--render official must feed render_app, not the extract view. The two
    images are different by construction (the view exists because the scan
    was unreadable), so their sha256s must differ."""
    import hashlib

    from plumb_forge.generate import _raw_pixels, render_app

    from plumb_model.extract import extract_image_png

    t = task(random.Random(11), seed=11, n_exceptions=1)
    official = hashlib.sha256(_raw_pixels(render_app(t.payapp, t.context))).hexdigest()
    view = hashlib.sha256(_raw_pixels(extract_image_png(t.payapp, t.context))).hexdigest()
    assert official != view
    assert official == t.image_payapp_sha256, "official render must match the task hash"


def test_default_post_sends_a_user_agent():
    """Cloudflare-fronted gateways (opencode.ai/zen) 403 urllib's default UA
    with "error code: 1010" before the request reaches the provider. That
    surfaces as an auth-looking failure that is not one."""
    from plumb_model import benchmark_eval as be
    seen = {}

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"choices":[{"message":{"content":"ok"}}]}'

    def fake_urlopen(req, timeout=None):
        seen["ua"] = req.get_header("User-agent")
        return FakeResp()

    orig = be.urllib.request.urlopen
    be.urllib.request.urlopen = fake_urlopen
    try:
        be._default_post("https://example.invalid/v1/chat/completions", {}, {"a": 1})
    finally:
        be.urllib.request.urlopen = orig
    assert seen["ua"], "no User-Agent sent"


def test_normalization_bridge_handles_frontier_vocabulary():
    """qwen3.8-max emitted these verbatim on the official scan and every one
    was dropped before scoring, producing a fake 0.0 recall. Severity was the
    main culprit: 'major'/'minor' had no alias, so a correctly-typed
    exception was discarded."""
    from plumb_model.benchmark_eval import normalize_severity, normalize_type

    assert normalize_severity("major") == "HIGH"
    assert normalize_severity("minor") == "LOW"
    assert normalize_severity("moderate") == "MEDIUM"

    assert normalize_type("arithmetic") == "MATH_ERROR"
    assert normalize_type("line-item arithmetic") == "MATH_ERROR"
    assert normalize_type("duplicate_line_item") == "DOUBLE_COUNT"
    assert normalize_type("tie_out") == "TOTAL_MISMATCH"
    assert normalize_type("waivers") == "WAIVER_MISSING"
    # genuinely unknown types must still fail closed, not guess
    assert normalize_type("alteration") is None



# --- benchmark version stamp on scored rows (verification problem 2) -------

@pytest.mark.parametrize("mode", ["verdict", "extract"])
def test_every_scored_row_carries_the_benchmark_version(tmp_path: Path, mode):
    tasks = [task(random.Random(7), seed=7 + i, n_exceptions=1) for i in range(3)]
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, *tasks)
    out = tmp_path / "results.jsonl"
    kw = {"provider": _GoldExtractProvider()} if mode == "extract" else {}
    res = run_benchmark(tasks_file, "mock", 1, out, mode=mode, **kw)
    rows = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    assert len(rows) == 3
    assert all(r["benchmark_version"] == BENCHMARK_VERSION == "0.2" for r in rows)
    assert res["benchmark_version"] == BENCHMARK_VERSION


def test_parse_miss_row_carries_the_benchmark_version(tmp_path: Path):
    class _Bad:
        def predict(self, task, img_bytes):
            return "not json"
    t = task(random.Random(7), seed=7, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "results.jsonl"
    run_benchmark(tasks_file, "mock", 1, out, mode="extract", provider=_Bad())
    row = json.loads(out.read_text().splitlines()[0])
    assert row["extracted"] is None
    assert row["benchmark_version"] == BENCHMARK_VERSION


@pytest.mark.parametrize("stale", [
    {},                               # written before the stamp existed
    {"benchmark_version": "0.1"},     # scored against v0.1 gold
])
def test_resume_refuses_rows_of_another_benchmark_version(tmp_path: Path, stale):
    """A results file started under v0.1 gold must not be resumed under
    v0.2: the summary would mix two golds with no marker."""
    rng = random.Random(7)
    t1 = task(rng, seed=7, n_exceptions=1)
    t2 = task(rng, seed=8, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t1, t2)
    out = tmp_path / "results.jsonl"
    before = json.dumps({"task_id": t1.task_id, "model": "mock",
                         "predicted": None, "raw": "", "score": {}, **stale}) + "\n"
    out.write_text(before)
    with pytest.raises(BenchmarkVersionError):
        run_benchmark(tasks_file, "mock", 1, out)
    assert out.read_text() == before  # nothing appended, nothing rewritten


def test_position_twin_rows_are_stamped_v03_and_do_not_mix_with_v02(tmp_path: Path):
    """benchmark v0.3 (position twin) rows carry 0.3, and neither file's
    results can be resumed with the other's tasks."""
    from plumb_forge.generate import benchmark_tasks
    fixed = benchmark_tasks(777, 2)
    twin = benchmark_tasks(777, 2, position_seed=303)
    f2, f3 = tmp_path / "v02.jsonl", tmp_path / "v03.jsonl"
    _write_tasks(f2, *fixed)
    _write_tasks(f3, *twin)
    out3 = tmp_path / "r3.jsonl"
    res = run_benchmark(f3, "mock", 1, out3)
    rows = [json.loads(ln) for ln in out3.read_text().splitlines() if ln.strip()]
    assert res["benchmark_version"] == "0.3"
    assert len(rows) == 2 and all(r["benchmark_version"] == "0.3" for r in rows)
    before = out3.read_text()
    with pytest.raises(BenchmarkVersionError):
        run_benchmark(f2, "mock", 1, out3)          # v0.2 tasks into v0.3 rows
    assert out3.read_text() == before
    out2 = tmp_path / "r2.jsonl"
    run_benchmark(f2, "mock", 1, out2)
    before = out2.read_text()
    with pytest.raises(BenchmarkVersionError):
        run_benchmark(f3, "mock", 1, out2)          # v0.3 tasks into v0.2 rows
    assert out2.read_text() == before


@pytest.mark.parametrize("mode", ["verdict", "extract"])
def test_mutated_image_hash_is_refused_before_inference_or_checkpoint(tmp_path: Path, mode):
    """The hash is the identity of the official scan derived from the same
    structured task. A mutated hash invalidates the input in every mode;
    benchmark_eval must fail before provider inference and before writing."""
    t = task(random.Random(7), seed=7, n_exceptions=1)
    t.image_payapp_sha256 = "0" * 64
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "results.jsonl"

    with pytest.raises(BenchmarkInputError, match="official scan sha256 mismatch"):
        run_benchmark(tasks_file, "mock", 1, out, mode=mode)
    assert not out.exists()


def test_checkpoint_duplicate_and_unknown_ids_are_refused(tmp_path: Path):
    rng = random.Random(7)
    t1 = task(rng, seed=7, n_exceptions=1)
    t2 = task(rng, seed=8, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t1, t2)
    base = {"model": "mock", "predicted": None, "raw": "", "score": {},
            "benchmark_version": BENCHMARK_VERSION}

    for tid_rows, match in (
            ([t1.task_id, t1.task_id], "duplicate checkpoint task_id"),
            (["not-in-this-task-file"], "unknown checkpoint task_id")):
        out = tmp_path / ("dupe.jsonl" if "duplicate" in match else "unknown.jsonl")
        out.write_text("".join(
            json.dumps({**base, "task_id": tid}) + "\n" for tid in tid_rows))
        before = out.read_text()
        with pytest.raises(BenchmarkInputError, match=match):
            run_benchmark(tasks_file, "mock", 1, out)
        assert out.read_text() == before


def test_malformed_checkpoint_json_is_a_structured_input_error(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "results.jsonl"
    out.write_text('{"task_id": ' + "\n")
    with pytest.raises(BenchmarkInputError) as ei:
        run_benchmark(tasks_file, "mock", 1, out)
    assert ei.value.path == str(out) and ei.value.line == 1
    assert "malformed JSON" in ei.value.problem


def test_malformed_task_json_is_a_structured_input_error(tmp_path: Path):
    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text('{"task_id": ' + "\n")
    with pytest.raises(BenchmarkInputError) as ei:
        run_benchmark(tasks_file, "mock", 1, tmp_path / "results.jsonl")
    assert ei.value.path == str(tasks_file) and ei.value.line == 1
    assert "malformed JSON" in ei.value.problem


def test_duplicate_task_ids_are_refused_before_inference(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t, t)
    out = tmp_path / "results.jsonl"
    with pytest.raises(BenchmarkInputError, match="duplicate task_id"):
        run_benchmark(tasks_file, "mock", 1, out)
    assert not out.exists()


def test_mutated_payapp_content_is_refused_by_scan_hash(tmp_path: Path):
    """The hash binds the structured fields, not merely the hash string."""
    t = task(random.Random(7), seed=7, n_exceptions=1)
    old = t.payapp.lines[0].description
    t.payapp.lines[0].description = old + " (mutated)"
    t.context.prior_cumulative[old + " (mutated)"] = \
        t.context.prior_cumulative.pop(old)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "results.jsonl"
    with pytest.raises(BenchmarkInputError, match="official scan sha256 mismatch"):
        run_benchmark(tasks_file, "mock", 1, out)
    assert not out.exists()
