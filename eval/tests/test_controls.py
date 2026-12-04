"""Answer-independent controls and the R15 pilot plumbing. No model."""

import hashlib
import json
from pathlib import Path

import pytest

from plumb_eval import controls, pilot, recorder, textpayload
from plumb_eval import floors as F
from plumb_forge.schema import Verdict

ROOT = Path(__file__).resolve().parents[2]
N = 60


@pytest.fixture(scope="module")
def tasks():
    return F.generate_benchmark(4243, N, 305)


def _v(*types):
    return controls.constant(types)


def test_modal_answer_uses_no_gold_and_breaks_ties_by_sorted_key():
    a, b = _v("MATH_ERROR"), _v("TOTAL_MISMATCH")
    key, exact, count = controls.modal_answer([b, a, b, a, None])
    assert key == ("MATH_ERROR",) and count == 2 and exact == a
    key, exact, count = controls.modal_answer([None, None, a])
    assert key == (controls.UNPARSED,) and exact is None and count == 2
    # `line` and order do not make a different answer
    x = Verdict.model_validate_json(_v("CO_EXCEEDED", "MATH_ERROR").model_dump_json())
    y = _v("MATH_ERROR", "CO_EXCEEDED")
    assert controls.answer_key(x) == controls.answer_key(y)


def test_shuffled_null_separates_matched_answers_from_a_constant(tasks):
    gold = [t.expected for t in tasks]
    matched = controls.shuffled_null(tasks, gold, permutations=500)
    assert matched["severity_weighted_recall"]["observed"] == 1.0
    assert matched["severity_weighted_recall"]["p_one_sided"] == round(1 / 501, 6)
    assert matched["verdict_accuracy"]["p_one_sided"] < 0.01
    const = controls.shuffled_null(tasks, [_v("MATH_ERROR")] * N, permutations=500)
    assert const["severity_weighted_recall"]["p_one_sided"] == 1.0
    assert const["severity_weighted_recall"]["null_95"] == [
        const["severity_weighted_recall"]["observed"]] * 2
    assert const["distinct_parsed_answers"] == 1


def test_shuffled_null_is_deterministic_and_counts_parse_misses(tasks):
    preds = [t.expected if i % 3 else None for i, t in enumerate(tasks)]
    a = controls.shuffled_null(tasks, preds, permutations=200)
    assert a == controls.shuffled_null(tasks, preds, permutations=200)
    assert a["severity_weighted_recall"]["observed"] < 1.0


def test_control_block_on_oracle_and_on_a_constant(tasks):
    cb = controls.control_block(tasks, [t.expected for t in tasks])
    d = cb["constant_modal"]["model_minus_constant"]["severity_weighted_recall"]
    assert cb["model"]["severity_weighted_recall"] == 1.0 and d["ci95"][0] > 0
    assert cb["constant_train_3"]["answer_types"] == list(controls.TRAIN_CONSTANTS[3])
    c3 = [_v(*controls.TRAIN_CONSTANTS[3])] * N
    cb = controls.control_block(tasks, c3)
    assert cb["constant_modal"]["share_of_answers"] == 1.0
    assert cb["constant_train_3"]["model_minus_constant"][
        "severity_weighted_recall"]["diff"] == 0.0
    assert cb["constant_modal"]["model_minus_constant"][
        "severity_weighted_recall"]["ci95"] == [0.0, 0.0]


def test_best_constants_is_an_argmax_and_nested_sizes_do_not_lose(tasks):
    got = controls.best_constants(tasks)
    sw = [got[k]["train_severity_weighted_recall"] for k in (1, 2, 3)]
    assert sw == sorted(sw) and len(got[3]["types"]) == 3


def test_both_system_prompts_are_frozen():
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    committed = json.loads((ROOT / "docs" / "LM_ZERO_SHOT.json").read_text())
    assert sha(textpayload.system_prompt()) == committed["system_prompt_sha256"]
    assert sha(textpayload.system_prompt_v2()) == (
        "07ee42e41d4a9ebe77bdc8fc0e5443d5caed6c28bee2c0ec9af18052fbfd7fe8")


def test_prompt_version_is_part_of_the_record_identity(tasks):
    t = tasks[0]
    m1, m2 = textpayload.messages(t), textpayload.messages(t, "text-v2")
    assert m1[1] == m2[1] and m1[0] != m2[0]
    assert "expected" not in m2[0]["content"]
    with pytest.raises(ValueError):
        textpayload.messages(t, "text-v3")
    row = recorder.cell_prompt_rows([t], "text-v2")[0]
    rec = {**row, "raw_completion": "{}"}
    records = {row["prompt_sha256"]: rec}
    assert recorder.completion_for(t, records, "text-v2") is rec
    assert recorder.completion_for(t, records) is None  # text-v1 prompt: not answered
    forged = {row["prompt_sha256"]: {**rec, "prompt_version": "text-v1"}}
    with pytest.raises(recorder.RecordError):
        recorder.completion_for(t, forged, "text-v2")


def test_pilot_rows_are_ordered_so_that_a_prefix_is_a_sample(tasks):
    twin = F.generate_benchmark(4243, N, 306)
    run = f"{pilot.PHI}.text-v1"
    by_version = {"0.3": tasks, "0.4": twin}   # two versions of the same ids
    rows = pilot.prompt_rows(run, by_version, n=10)
    ids = pilot.sample_ids(tasks, 10)
    seen = []
    for r in rows:
        if r["task_id"] not in seen:
            seen.append(r["task_id"])
    assert seen == ids
    assert all("expected" not in json.dumps(r) for r in rows)
    recs = {r["prompt_sha256"]: {**r, "raw_completion": ""} for r in rows
            if r["task_id"] in ids[:4]}
    assert pilot.complete_prefix(run, by_version, recs, n=10) == 4
    assert pilot.N == 60 and pilot.MIN_N == 30 and len(pilot.RUNS) == 3


def test_committed_controls_agree_with_the_registered_row():
    zs = json.loads((ROOT / "docs" / "LM_ZERO_SHOT.json").read_text())
    lc = json.loads((ROOT / "docs" / "LM_CONTROLS.json").read_text())
    for name, blk in lc["registered_rows"].items():
        assert blk["n"] == zs["models"][name]["n"] and "post hoc" in blk["label"]
        for v, cb in blk["versions"].items():
            m = zs["models"][name]["versions"][v]["model"]
            for k in ("severity_weighted_recall", "verdict_accuracy", "flag_rate"):
                assert cb["model"][k] == m[k]
    assert lc["controls"]["constant_train_k"]["types"]["3"] == list(
        controls.TRAIN_CONSTANTS[3])
