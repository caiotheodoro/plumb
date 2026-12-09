"""Run recorder, text payload, rule program and the language-model row
analysis (docs/DECISIONS.md R10). No model is called here."""

import json
import re
from pathlib import Path

import pytest
from plumb_forge.schema import Verdict
from plumb_forge.verify import verify

from plumb_eval import floors as F
from plumb_eval import lmrow, recorder, rule_program, textpayload

ROOT = Path(__file__).resolve().parents[2]
N = 120


@pytest.fixture(scope="module")
def fixed():
    return F.generate_benchmark(4243, N)


@pytest.fixture(scope="module")
def twin():
    return F.generate_benchmark(4243, N, 305)


def _types(v):
    return sorted(e.type.value for e in v.exceptions)


# --- payload ---------------------------------------------------------------

def test_payload_does_not_depend_on_gold(fixed):
    t = fixed[0]
    before = textpayload.render_payload(t)
    blank = t.model_copy(update={"expected": Verdict(verdict="PASS")})
    assert textpayload.render_payload(blank) == before
    for msg in textpayload.messages(t):
        assert "expected" not in msg["content"]


def test_payload_carries_every_field_the_oracle_reads(fixed, twin):
    """A program that sees only the payload text reproduces the oracle's
    exceptions, type and line. If a gold-relevant field were missing it
    could not. The one permitted difference is a retainage half-cent tie:
    the program rounds half-up in Decimal, the oracle rounds a binary float
    (docs/DECISIONS.md R11 lists every such task on the benchmark)."""
    tasks = fixed + twin
    differ = []
    for t in tasks:
        a = sorted((e.type.value, e.line) for e in lmrow.rule_predict(t).exceptions)
        b = sorted((e.type.value, e.line)
                   for e in verify(t.payapp, t.context).exceptions)
        if a != b:
            differ.append(set(a) ^ set(b))
    assert len(differ) <= 0.02 * len(tasks), len(differ)
    assert all(d == {("RETAINAGE_ERROR", "G702 (4)")} for d in differ), differ


def test_payload_prints_descriptions_untruncated(fixed):
    for t in fixed[:40]:
        text = textpayload.render_payload(t)
        for ln in t.payapp.lines:
            assert f"| {ln.description} |" in text


def test_system_prompt_names_every_type_with_its_severity():
    from plumb_forge.verify import _SEV
    s = textpayload.system_prompt()
    from plumb_forge.schema import HISTORICAL_EXCEPTION_TYPES
    for t in HISTORICAL_EXCEPTION_TYPES:
        sev = _SEV[t]
        assert f"- {t.value} (severity {sev.value})" in s
    assert "PERCENT_INCONSISTENT" not in s


def test_rule_program_reads_text_only_and_uses_decimal():
    src = (ROOT / "eval" / "plumb_eval" / "rule_program.py").read_text()
    imports = re.findall(r"^\s*(?:from|import)\s+([\w.]+)", src, re.M)
    assert "plumb_forge.generate" not in imports and "verify(" not in src
    assert "float(" not in src
    import inspect
    assert list(inspect.signature(rule_program.check_payload).parameters) == ["text"]


# --- parsing ---------------------------------------------------------------

@pytest.mark.parametrize("raw,n", [
    ('{"verdict": "PASS", "exceptions": []}', 0),
    ('```json\n{"verdict": "FLAG", "exceptions": [{"type": "MATH_ERROR", '
     '"severity": "HIGH", "line": "Tile"}]}\n```', 1),
    ('Sure. {"verdict": "FLAG", "exceptions": [{"type": "WAIVER_MISSING", '
     '"severity": "MEDIUM"}]} done', 1),
])
def test_parse_accepts(raw, n):
    v = recorder.parse_completion(raw)
    assert v is not None and len(v.exceptions) == n


@pytest.mark.parametrize("raw", [
    "", None, "PASS", '{"verdict": "pass", "exceptions": []}',
    '{"verdict": "FLAG", "exceptions": [{"type": "TYPO", "severity": "HIGH"}]}',
    '{"verdict": "FLAG", "exceptions": [{"type": "MATH_ERROR"}]}',
    '{"verdict": "FLAG", "exceptions": "MATH_ERROR"}',
    '{"verdict": "FLAG", "exceptions": [{"type": "MATH_ERROR", "severity": "HIGH"',
])
def test_parse_miss_is_not_repaired(raw):
    assert recorder.parse_completion(raw) is None


def test_verdict_fail_is_a_parse_miss():
    # R10: the verdict string is exactly PASS or FLAG. A model that writes
    # FAIL with otherwise valid exceptions is not read as FLAG.
    raw = ('{"verdict": "FAIL", "exceptions": [{"type": "MATH_ERROR", '
           '"severity": "HIGH", "line": "Tile"}]}')
    assert recorder.parse_completion(raw) is None
    assert recorder.parse_completion(raw.replace("FAIL", "FLAG")) is not None


def test_system_prompt_hash_is_the_frozen_one():
    import hashlib
    assert hashlib.sha256(textpayload.system_prompt().encode()).hexdigest() == (
        "228d485543b6d1dc475b9def5e7debf734a4f1922e76bf31d9a4362d27370d2c")


def test_registered_floor_and_plan_are_pinned():
    assert lmrow.FLOOR == "cues_position_blind"
    assert lmrow.PLANNED == {"qwen2.5-0.5b-instruct-q4_k_m": 200,
                             "qwen2.5-1.5b-instruct-q4_k_m": 100,
                             "qwen2.5-3b-instruct-q4_k_m": 1000}
    assert lmrow.PROTOCOL["qwen2.5-3b-instruct-q4_k_m"] == "R12"


def test_exact_binomial_interval():
    lo, hi = lmrow.exact_binomial_ci(0, 35)
    assert lo == 0.0 and abs(hi - (1 - 0.025 ** (1 / 35))) < 1e-3
    assert lmrow.exact_binomial_ci(35, 35)[1] == 1.0
    lo, hi = lmrow.exact_binomial_ci(5, 10)
    assert abs(lo - 0.1871) < 2e-3 and abs(hi - 0.8129) < 2e-3


# --- recorder --------------------------------------------------------------

def _record(row, raw, model="m" * 64):
    return {"schema": recorder.RECORD_SCHEMA, "task_id": row["task_id"],
            "benchmark_versions": row["benchmark_versions"],
            "task_signatures": row["task_signatures"],
            "prompt_version": row["prompt_version"],
            "prompt_sha256": row["prompt_sha256"], "raw_completion": raw,
            "finish_reason": "stop", "prompt_tokens": 10,
            "completion_tokens": 5, "wall_s": 1.0, "cpu_s": 2.0,
            "model_id": "test", "model_file_sha256": model,
            "model_file_bytes": 1, "decoding": {"temperature": 0.0},
            "runtime": "none", "threads": 1, "cpu": "none", "gpu": None}


def _gold_json(v):
    return json.dumps({"verdict": v.verdict, "exceptions": [
        {"type": e.type.value, "severity": e.severity.value, "line": e.line}
        for e in v.exceptions]})


def _write(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


@pytest.fixture(scope="module")
def rows(fixed, twin):
    ba, bb = {t.task_id: t for t in fixed}, {t.task_id: t for t in twin}
    order = recorder.subset_order([t.task_id for t in fixed], lmrow.SALT)
    return order, ba, bb, recorder.prompt_rows([(ba[i], bb[i]) for i in order[:12]])


def test_prompt_rows_carry_no_gold_and_merge_identical_pairs(rows, fixed, twin):
    order, ba, bb, pr = rows
    assert all(set(r) == {"task_id", "benchmark_versions", "task_signatures",
                          "prompt_version", "prompt_sha256", "messages"}
               for r in pr)
    same = sum(ba[i].signature == bb[i].signature for i in order[:12])
    assert len(pr) == 12 + (12 - same)
    assert any(r["benchmark_versions"] == ["0.2", "0.3"] for r in pr)


def test_generator_imports_no_benchmark_code():
    src = (ROOT / "eval" / "scripts" / "lm_generate.py").read_text()
    imports = re.findall(r"^\s*(?:from|import)\s+([\w.]+)", src, re.M)
    assert not [m for m in imports if m.startswith("plumb")], imports
    assert "expected" not in src


def test_strict_loading(tmp_path, rows):
    _, _, _, pr = rows
    good = [_record(r, "{}") for r in pr[:3]]
    assert len(recorder.load_records(_write(tmp_path / "ok.jsonl", good))) == 3
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps(good[0]) + "\n" + '{"schema": "plumb.run_rec')
    with pytest.raises(recorder.RecordError, match="malformed"):
        recorder.load_records(p)
    with pytest.raises(recorder.RecordError, match="duplicate"):
        recorder.load_records(_write(p, [good[0], good[0]]))
    short = dict(good[1])
    del short["raw_completion"]
    with pytest.raises(recorder.RecordError, match="missing keys"):
        recorder.load_records(_write(p, [good[0], short]))
    with pytest.raises(recorder.RecordError, match="second model"):
        recorder.load_records(_write(p, [good[0], _record(pr[1], "{}", "n" * 64)]))
    with pytest.raises(recorder.RecordError, match="schema"):
        recorder.load_records(_write(p, [dict(good[0], schema="other/9")]))


def test_a_record_cannot_be_attached_to_another_task(rows):
    order, ba, bb, pr = rows
    r = _record(pr[0], "{}")
    r["task_id"] = "pay-0-0"
    with pytest.raises(recorder.RecordError, match="does not belong"):
        recorder.completion_for(ba[order[0]], {r["prompt_sha256"]: r})


def test_block_from_gold_completions_scores_one_and_prefix_is_honest(rows, fixed, twin):
    order, ba, bb, pr = rows
    gold = {}
    for r in pr:
        by = ba if "0.2" in r["benchmark_versions"] else bb
        gold[r["prompt_sha256"]] = _record(r, _gold_json(by[r["task_id"]].expected))
    blk = lmrow.model_block("test", gold, fixed, twin)
    assert blk["n"] == 12
    for v in ("v0.2", "v0.3"):
        m = blk["versions"][v]["model"]
        assert m["severity_weighted_recall"] == 1.0 and m["located_recall"] == 1.0
        assert m["verdict_field_accuracy"] == 1.0 and m["parse_rate"] == 1.0
        assert blk["versions"][v]["comparators"]["always_pass"]["precision"] is None
    assert blk["effort_analysed_sample"]["calls"] == len(pr)
    assert blk["effort_analysed_sample"]["cpu_s"] == 2.0 * len(pr)
    # drop the answer to the 5th task: the analysed prefix stops at 4,
    # whatever was answered after it
    fifth = textpayload.prompt_sha256(textpayload.messages(ba[order[4]]))
    cut = {k: v for k, v in gold.items() if k != fifth}
    assert lmrow.model_block("test", cut, fixed, twin)["n"] == 4


def test_unparseable_completions_score_as_misses(rows, fixed, twin):
    order, ba, bb, pr = rows
    junk = {r["prompt_sha256"]: _record(r, "I think it is fine.") for r in pr}
    m = lmrow.model_block("test", junk, fixed, twin)["versions"]["v0.2"]["model"]
    assert m["parse_rate"] == 0.0 and m["severity_weighted_recall"] == 0.0
    assert m["verdict_accuracy"] == 0.0


def test_holm_step_down():
    adj = lmrow.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj == {"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5}


# --- committed artifact ----------------------------------------------------

def test_committed_report_matches_its_protocol_constants():
    rep = json.loads((ROOT / "docs" / "LM_ZERO_SHOT.json").read_text())
    assert rep["prompt_version"] == textpayload.PROMPT_VERSION
    assert rep["system_prompt_sha256"] == (
        "228d485543b6d1dc475b9def5e7debf734a4f1922e76bf31d9a4362d27370d2c")
    assert rep["sample"]["order_sha256"] == (
        "22c19b7bd51ae07daff2560ac0aa44b6a5eaff784e7c0a320fa81337a857091a")
    assert rep["holm"]["family_size"] == 12
    shas = {"qwen2.5-0.5b-instruct-q4_k_m":
            "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
            "qwen2.5-1.5b-instruct-q4_k_m":
            "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
            "qwen2.5-3b-instruct-q4_k_m":
            "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"}
    for name, blk in rep["models"].items():
        assert blk["run"]["model_file_sha256"] == shas[name]
        assert blk["run"]["decoding"]["temperature"] == 0.0
        assert blk["run"]["threads"] == 4
        assert 0 < blk["n"] <= blk["planned_n"]
    r12 = "qwen2.5-3b-instruct-q4_k_m"
    if r12 in rep["models"]:
        # R12: its six contrasts are their own family; R11's are untouched.
        assert rep["holm_r12"]["family_size"] == 6
        assert all(k.startswith(r12) for k in rep["holm_r12"]["p_holm"])
        assert not any(k.startswith(r12) for k in rep["holm"]["p_holm"])
        e = rep["models"][r12]["effort_all_recorded_calls"]
        # every R12 record carries its timestamps, and none predates the
        # push of the freeze commit (eb1fbce, before 2026-12-03T04:07:33Z)
        assert e["calls_with_timestamps"] == e["calls"]
        assert e["first_call_started_at_utc"] >= "2026-12-03T04:07:33Z"
        assert e["last_call_finished_at_utc"] <= "2026-12-03T23:00:00Z"
    for blk in rep["models"].values():
        assert "flag_all" in blk["versions"]["v0.2"]["comparators"]
    tc = rep["thread_count_check"]
    art = ROOT / "docs" / "artifacts"
    reg = {r["prompt_sha256"]: r for r in (
        json.loads(line) for line in (art / "lm_zero_shot" /
        "completions.qwen2.5-3b-instruct-q4_k_m.jsonl").read_text().splitlines())}
    one = []
    for name in ("one_thread.discarded.jsonl", "one_thread.reanswered.jsonl"):
        one.extend(json.loads(line) for line in
                   (art / "lm_thread_check" / name).read_text().splitlines())
    overlap = [r for r in one if r["prompt_sha256"] in reg]
    diff = [r for r in overlap
            if r["raw_completion"] != reg[r["prompt_sha256"]]["raw_completion"]]
    assert tc["overlapping_registered_prompts"] == len(overlap)
    assert tc["differing_raw_completions"] == len(diff)
    assert tc["predeclared_reanswered_prompts"] == 4
    assert tc["predeclared_reanswered_differing"] == 1


# --- R12 shards and the thread check (R14) ----------------------------------

def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "eval" / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shard_merge_orders_and_refuses():
    m = _load_script("lm_merge_shards")
    prompts = [{"prompt_sha256": h} for h in "abcd"]
    def rec(h, **kw):
        return {"prompt_sha256": h, "threads": 4, **kw}
    assert [r["prompt_sha256"] for r in m.merge(
        prompts, [[rec("c"), rec("a")], [rec("b")]])] == ["a", "b", "c"]
    with pytest.raises(ValueError, match="two records"):
        m.merge(prompts, [[rec("a")], [rec("a")]])
    with pytest.raises(ValueError, match="not in the prompt file"):
        m.merge(prompts, [[rec("z")]])
    with pytest.raises(ValueError, match="threads"):
        m.merge(prompts, [[rec("a")], [rec("b", threads=1)]])


def test_thread_count_changes_one_greedy_answer_of_four():
    """The committed thread check: four prompts answered with four threads
    in the registered run and again with one thread; then the prompt that
    differed, answered again by a new four-thread process."""
    d = ROOT / "docs" / "artifacts"
    main = d / "lm_zero_shot" / "completions.qwen2.5-3b-instruct-q4_k_m.jsonl"
    if not main.exists():
        pytest.skip("the R12 completions are not committed yet")
    def read(p):
        return [json.loads(ln) for ln in p.read_text().splitlines()]
    reg = {r["prompt_sha256"]: r for r in read(main)}
    one = read(d / "lm_thread_check" / "one_thread.reanswered.jsonl")
    assert len(one) == 4 and all(r["threads"] == 1 for r in one)
    assert all(reg[r["prompt_sha256"]]["threads"] == 4 for r in one)
    differ = [r for r in one
              if r["raw_completion"] != reg[r["prompt_sha256"]]["raw_completion"]]
    assert len(differ) == 1
    cold = read(d / "lm_thread_check" / "four_threads.cold_process.jsonl")
    assert len(cold) == 1 and cold[0]["threads"] == 4
    assert cold[0]["prompt_sha256"] == differ[0]["prompt_sha256"]
    assert cold[0]["raw_completion"] == reg[cold[0]["prompt_sha256"]]["raw_completion"]
    # none of the discarded one-thread records is in the registered file
    gone = read(d / "lm_thread_check" / "one_thread.discarded.jsonl")
    assert gone and all(r["threads"] == 1 for r in gone)
    assert not any(r["threads"] != 4 for r in reg.values())

