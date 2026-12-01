"""Path-A text rendering: render_text, assistant_json, dataset builder."""

from __future__ import annotations

import json
import os
import re

import pytest

from plumb_curriculum.textdata import (
    SYSTEM_PROMPT_TEXT,
    assistant_json,
    build_dataset,
    build_eval_records,
    render_text,
)
from plumb_curriculum.reward import render as render_proposal
from plumb_curriculum.schema import Proposal
from plumb_forge.schema import ExceptionType


def _task(seed=700, injections=(ExceptionType.MATH_ERROR,), difficulty=0.5):
    p = Proposal(seed=seed, injections=list(injections), n_exceptions=len(injections),
                 difficulty=difficulty)
    t = render_proposal(p)
    assert t is not None
    return t


def test_render_text_contains_key_fields():
    t = _task()
    txt = render_text(t)
    assert "APPLICATION AND CERTIFICATION FOR PAYMENT" in txt
    assert "SCHEDULE OF VALUES" in txt
    assert "CONTRACT CONTEXT" in txt
    assert "$" in txt
    assert any(l.description for l in t.payapp.lines)  # lines rendered


def test_render_text_is_deterministic():
    assert render_text(_task(seed=701)) == render_text(_task(seed=701))


def test_assistant_json_is_camelcase_parseable():
    t = _task(seed=702)
    blob = assistant_json(t)
    data = json.loads(blob)
    assert data["verdict"] in ("PASS", "FLAG")
    for e in data["exceptions"]:
        assert "type" in e and "severity" in e and "corrected" in e


def test_build_dataset_messages_format(tmp_path):
    src = tmp_path / "tasks.jsonl"
    with open(src, "w") as f:
        for i in range(12):
            f.write(_task(seed=800 + i).model_dump_json() + "\n")
    out = tmp_path / "ds"
    st = build_dataset(src, out)
    assert st["train"] + st["valid"] == 12
    row = json.loads(open(out / "train.jsonl").readline())
    roles = [m["role"] for m in row["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert row["messages"][0]["content"] == SYSTEM_PROMPT_TEXT
    # assistant content must parse as a verdict JSON
    json.loads(row["messages"][2]["content"])


def test_build_eval_records(tmp_path):
    src = tmp_path / "bench.jsonl"
    with open(src, "w") as f:
        for i in range(5):
            f.write(_task(seed=900 + i).model_dump_json() + "\n")
    out = tmp_path / "eval" / "benchmark.jsonl"
    st = build_eval_records(src, out)
    assert st["n"] == 5
    rec = json.loads(open(out).readline())
    assert "text" in rec and "expected_forge" in rec and "task_id" in rec
    assert rec["expected_forge"]["verdict"] in ("PASS", "FLAG")


# --- benchmark v0.2: the Path-A eval path is re-golded and stamped ---------

_MONEY = re.compile(r"-?\d+\.\d{2}\b")


def _as_v01(t):
    """The same task with its stored gold as benchmark v0.1 wrote it: money
    printed with `:g` (six significant digits) instead of cents."""
    t = t.model_copy(deep=True)
    for e in t.expected.exceptions:
        for field in ("observed", "corrected", "correction"):
            setattr(e, field, _MONEY.sub(
                lambda m: f"{float(m.group()):g}", getattr(e, field)))
    return t


def _bench(n=30):
    types = list(ExceptionType)
    return [_task(seed=1000 + i, injections=(types[i % len(types)],))
            for i in range(n)]


def test_build_eval_records_regolds_a_v01_file(tmp_path):
    """A v0.1 input must produce v0.2 `expected_forge`, not a copy of the
    stale stored gold (verification-plumb.md problem 1)."""
    from plumb_forge.schema import Verdict
    from plumb_forge.score import score_predictions, summarize
    from plumb_forge.verify import verify

    v02 = _bench()
    v01 = [_as_v01(t) for t in v02]
    n_stale = sum(a.expected != b.expected for a, b in zip(v01, v02))
    assert n_stale > 0, "fixture must contain stale gold"

    src = tmp_path / "bench_v01.jsonl"
    src.write_text("".join(t.model_dump_json() + "\n" for t in v01))
    out = tmp_path / "eval" / "benchmark.jsonl"
    st = build_eval_records(src, out)
    recs = [json.loads(l) for l in open(out)]

    assert st["regolded"] == n_stale and st["n"] == len(v02)
    got = [Verdict.model_validate(r["expected_forge"]) for r in recs]
    # equal to a fresh oracle run and to the v0.2 gold; not the v0.1 input
    assert got == [verify(t.payapp, t.context) for t in v01]
    assert got == [t.expected for t in v02]
    assert got != [t.expected for t in v01]
    # the rendered input text does not depend on the gold version
    assert [r["text"] for r in recs] == [render_text(t) for t in v02]

    # Scoring consequence: a predictor with every type right and every
    # figure exact to the cent scores 1.0 on the built records and < 1.0
    # against the stale gold this function used to copy through.
    exact = [verify(t.payapp, t.context) for t in v01]
    on_built = summarize([score_predictions(g, p) for g, p in zip(got, exact)])
    on_stale = summarize([score_predictions(t.expected, p)
                          for t, p in zip(v01, exact)])
    assert on_built["corrected_figure_exact_match"] == 1.0
    assert on_stale["corrected_figure_exact_match"] < 1.0


def test_build_eval_records_is_a_noop_on_v02_gold(tmp_path):
    v02 = _bench(8)
    src = tmp_path / "bench.jsonl"
    src.write_text("".join(t.model_dump_json() + "\n" for t in v02))
    st = build_eval_records(src, tmp_path / "out.jsonl")
    assert st["regolded"] == 0
    recs = [json.loads(l) for l in open(tmp_path / "out.jsonl")]
    assert [r["expected_forge"] for r in recs] == \
        [t.expected.model_dump(mode="json") for t in v02]


def test_build_eval_records_stamps_the_benchmark_version(tmp_path):
    from plumb_forge import BENCHMARK_VERSION
    src = tmp_path / "bench.jsonl"
    src.write_text("".join(t.model_dump_json() + "\n" for t in _bench(4)))
    st = build_eval_records(src, tmp_path / "out.jsonl")
    assert st["benchmark_version"] == BENCHMARK_VERSION == "0.2"
    for line in open(tmp_path / "out.jsonl"):
        assert json.loads(line)["benchmark_version"] == BENCHMARK_VERSION


def test_build_eval_records_refuses_to_relabel(tmp_path):
    """Re-golding refreshes figures only. Gold whose exception *types*
    disagree with the oracle is refused, and no records file is written."""
    t = _bench(1)[0]
    t.expected.exceptions = []
    t.expected.verdict = "PASS"
    src = tmp_path / "bench.jsonl"
    src.write_text(t.model_dump_json() + "\n")
    out = tmp_path / "out.jsonl"
    with pytest.raises(ValueError, match="refusing to re-label"):
        build_eval_records(src, out)
    assert not out.exists()
