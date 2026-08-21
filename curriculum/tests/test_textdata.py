"""Path-A text rendering: render_text, assistant_json, dataset builder."""

from __future__ import annotations

import json
import os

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