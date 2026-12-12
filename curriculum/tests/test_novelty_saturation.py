"""R54 lattice-aware novelty metric and offline saturation-analysis tests."""

from __future__ import annotations

import importlib.util
import math
from types import SimpleNamespace

import pytest
from plumb_forge.contamination import (
    plant_composite_copy,
    plant_noise_padded_copy,
    plant_one_cent_copy,
    plant_stale_signature_copy,
    plant_zero_padded_copy,
)
from plumb_forge.schema import ExceptionType

from plumb_curriculum.buffer import BufferEntry, TaskBuffer, content_dump, numeric_shingles
from plumb_curriculum.reward import render
from plumb_curriculum.schema import Proposal

SPEC = importlib.util.spec_from_file_location(
    "novelty_saturation_script",
    __file__.replace("tests/test_novelty_saturation.py", "scripts/novelty_saturation.py"),
)
assert SPEC is not None and SPEC.loader is not None
ns = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ns)


def _entry(seed: int, injections=None, difficulty: float = 0.5) -> BufferEntry:
    injections = [ExceptionType.MATH_ERROR] if injections is None else injections
    p = Proposal(seed=seed, injections=injections, n_exceptions=len(injections),
                 difficulty=difficulty, n_lines=6, n_decoy=1, state="DEFAULT")
    t = render(p)
    assert t is not None
    return BufferEntry(proposal=p, task=t)


def test_numeric_shingles_exact_and_independent_content():
    a = _entry(11)
    b = _entry(12)
    assert numeric_shingles(content_dump(a.task)) == numeric_shingles(content_dump(a.task))
    assert numeric_shingles(content_dump(a.task)) != numeric_shingles(content_dump(b.task))


def test_exact_duplicate_zero_for_every_candidate():
    a = _entry(20)
    buf = TaskBuffer([a])
    for candidate in ns.CANDIDATES:
        assert buf.novelty_candidate(a.proposal, a.task, candidate) == 0.0
        stale = plant_stale_signature_copy(a.task)
        assert buf.contains_exact(stale)
        assert buf.novelty_candidate(a.proposal, stale, candidate) == 0.0


def test_type_identity_alone_does_not_reject_independent_content():
    a = _entry(11)
    b = _entry(12)
    assert a.proposal.type_key() == b.proposal.type_key()
    buf = TaskBuffer([a])
    assert buf.novelty_candidate(b.proposal, b.task, "legacy_max_type_content") < ns.FLOOR
    assert buf.novelty_candidate(b.proposal, b.task, "numeric_money_guard") >= ns.FLOOR
    assert buf.numeric_content_similarity_max(b.task) < 1.0 - ns.FLOOR


def test_near_duplicate_controls_reject_in_numeric_money_guard():
    base = _entry(812_345, difficulty=0.55)
    noise = _entry(812_346, injections=[], difficulty=0.3)
    copies = [
        plant_one_cent_copy(base.task),
        ns.mutation_copy(base.task),
        ns.paraphrase_copy(base.task),
        plant_composite_copy(base.task, seed=7),
        plant_zero_padded_copy(base.task, seed=7),
        plant_noise_padded_copy(base.task, noise.task, seed=7),
    ]
    buf = TaskBuffer([base])
    for copy in copies:
        assert buf.novelty_candidate(base.proposal, copy, "numeric_money_guard") == 0.0


def test_type_confused_copy_cannot_open_numeric_money_guard():
    base = _entry(812_345, difficulty=0.55)
    confused = base.proposal.model_copy(deep=True)
    confused.injections = [ExceptionType.WAIVER_MISSING]
    confused.difficulty = 0.05
    buf = TaskBuffer([base])
    copy = plant_one_cent_copy(base.task)
    assert buf.novelty_candidate(confused, copy, "numeric_money_guard") == 0.0


def test_ordering_determinism_for_fixed_input_order():
    entries = ns.uniform_mock_entries(10)
    first = ns.filter_buffer(entries, "numeric_money_guard")
    second = ns.filter_buffer(list(entries), "numeric_money_guard")
    assert first == second
    assert first["accepted_indices"] == sorted(first["accepted_indices"])


def test_floor_is_not_weakened_and_novelty_is_unit_interval():
    assert ns.FLOOR == pytest.approx(0.3)
    a = _entry(30)
    b = _entry(31)
    buf = TaskBuffer([a])
    value = buf.novelty_candidate(b.proposal, b.task, "numeric_money_guard")
    assert math.isfinite(value)
    assert 0.0 <= value <= 1.0


def test_nonfinite_and_type_confusion_fail_closed():
    a = _entry(40)
    b = _entry(41)
    nan_proposal = Proposal.model_construct(
        seed=42, n_lines=6, n_decoy=1, n_exceptions=1,
        injections=[ExceptionType.MATH_ERROR], difficulty=float("nan"),
        state="DEFAULT", rationale="", scaffold=None,
    )
    buf = TaskBuffer([a])
    assert buf.novelty_candidate(nan_proposal, b.task, "numeric_money_guard") == 0.0
    assert buf.novelty_candidate(SimpleNamespace(seed=42), b.task, "numeric_money_guard") == 0.0
    assert buf.novelty_candidate(b.proposal, SimpleNamespace(signature="x"), "numeric_money_guard") == 0.0


def test_grow_refuses_floor_weakening_and_defaults_to_money_guard():
    from click.testing import CliRunner

    from plumb_curriculum.cli import grow
    option = next(p for p in grow.params if p.name == "novelty_metric")
    assert option.default == "numeric_money_guard"
    result = CliRunner().invoke(grow, ["--n", "0", "--backend", "mock", "--novelty-floor", "0.1"])
    assert result.exit_code != 0
    assert "novelty floor cannot be below 0.3" in result.output


def test_analysis_fixture_reproducibility_and_committed_artifact_schema():
    first = ns.uniform_mock_entries(8)
    second = ns.uniform_mock_entries(8)
    digest_first = ns.sha256_bytes("\n".join(e.model_dump_json() for e in first).encode())
    digest_second = ns.sha256_bytes("\n".join(e.model_dump_json() for e in second).encode())
    assert digest_first == digest_second
    assert ns.OUT.exists()
    import json
    artifact = json.loads(ns.OUT.read_text())
    assert artifact["schema"] == "plumb.novelty_saturation/1"
    assert artifact["floor"] == pytest.approx(0.3)
    assert artifact["candidate_order"] == list(ns.CANDIDATES)
