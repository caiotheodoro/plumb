"""Proposer parsing + mock determinism."""

from __future__ import annotations

import json

import pytest

from plumb_forge.schema import ExceptionType

from plumb_curriculum.proposer import (
    MockProposer,
    extract_json,
    parse_proposal,
    schema_description,
)
from plumb_curriculum.schema import Proposal


def test_extract_json_from_wrapper():
    text = "Here you go:\n```json\n{\"seed\": 1, \"difficulty\": 0.5}\n```"
    blob = extract_json(text)
    assert json.loads(blob) == {"seed": 1, "difficulty": 0.5}


def test_extract_json_balanced_nested():
    text = '{"a": {"b": [1, 2, {"c": "}"}]}, "d": 1} trailing'
    blob = extract_json(text)
    assert json.loads(blob)["a"]["b"][2]["c"] == "}"


def test_parse_proposal_roundtrip():
    p = Proposal(seed=1, injections=[ExceptionType.MATH_ERROR], n_exceptions=1,
                 difficulty=0.8, rationale="hard")
    parsed = parse_proposal(p.model_dump_json())
    assert parsed == p


def test_parse_proposal_repairs_unquoted_hex_seed():
    raw = '{"seed": 84402e075f20, "n_lines": 6, "n_decoy": 1, "n_exceptions": 1, "injections": ["MATH_ERROR"], "difficulty": 0.47, "state": "CA"}'
    parsed = parse_proposal(raw)
    assert parsed is not None
    assert parsed.n_lines == 6
    assert parsed.difficulty == 0.47


def test_parse_proposal_repairs_ollama_hex_token():
    raw = '{"seed": 183719989c91, "n_lines": 6, "n_decoy": 1, "n_exceptions": 1, "injections": ["TOTAL_MISMATCH"], "difficulty": 0.46, "state": "CA", "rationale": "ok"}'
    parsed = parse_proposal(raw)
    assert parsed is not None
    assert parsed.n_lines == 6


def test_parse_proposal_coerces_quoted_hex_seed():
    blob = json.dumps({
        "seed": "84402e075f20", "n_lines": 6, "n_decoy": 1, "n_exceptions": 1,
        "injections": [ExceptionType.MATH_ERROR.value], "difficulty": 0.47,
        "state": "CA",
    })
    parsed = parse_proposal(blob)
    assert parsed is not None
    assert parsed.injections == [ExceptionType.MATH_ERROR]


def test_parse_proposal_rejects_bad_schema():
    assert parse_proposal("not json at all") is None
    assert parse_proposal("") is None
    assert parse_proposal(None) is None
    assert parse_proposal("{}") is None  # missing required seed


def test_parse_proposal_rejects_inconsistent_exception_count():
    blob = json.dumps({
        "seed": 2, "n_exceptions": 2, "injections": [ExceptionType.MATH_ERROR.value]})
    assert parse_proposal(blob) is None


def test_mock_proposer_deterministic():
    a = MockProposer().propose([], [], seed=7)
    b = MockProposer().propose([], [], seed=7)
    assert a == b


def test_mock_proposer_produces_valid_proposals():
    for seed in range(20):
        p = MockProposer().propose([], [], seed=seed)
        assert 4 <= p.n_lines <= 8
        assert 0 <= p.n_decoy <= 3
        assert len(p.injections) == p.n_exceptions
        assert 0.0 <= p.difficulty <= 1.0
        assert p.state in ("DEFAULT", "CA", "TX", "WA")


def test_schema_description_mentions_exception_types():
    desc = schema_description()
    assert ExceptionType.MATH_ERROR.value in desc
    assert ExceptionType.DOUBLE_COUNT.value in desc