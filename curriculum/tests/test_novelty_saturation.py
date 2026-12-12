"""R54 lattice-aware novelty metric and offline saturation-analysis tests."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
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


def _seed_one_buffer_file(path: Path) -> None:
    from plumb_curriculum.proposer import MockProposer

    proposal = MockProposer().propose([], [], seed=1)
    task = render(proposal)
    assert task is not None
    path.write_text(BufferEntry(proposal=proposal, task=task).model_dump_json() + "\n")


def test_cli_floor_rejects_nonfinite_and_exact_seed18_low_novelty_probe(tmp_path):
    """R55 regression: seed 18 novelty is 0.1825, so 0.3 rejects and NaN cannot accept."""
    from click.testing import CliRunner

    from plumb_curriculum.cli import grow

    buffer_path = tmp_path / "buffer.jsonl"
    for floor in ("nan", "inf", "-inf"):
        _seed_one_buffer_file(buffer_path)
        before = buffer_path.read_bytes()
        result = CliRunner().invoke(grow, [
            "--n", "1", "--backend", "mock", "--base-seed", "18",
            "--novelty-floor", floor, "--novelty-metric", "legacy_max_type_content",
            "--buffer", str(buffer_path),
        ])
        assert result.exit_code != 0
        assert "novelty floor must be a finite float" in result.output
        assert buffer_path.read_bytes() == before

    _seed_one_buffer_file(buffer_path)
    result = CliRunner().invoke(grow, [
        "--n", "1", "--backend", "mock", "--base-seed", "18",
        "--novelty-floor", "0.3", "--novelty-metric", "legacy_max_type_content",
        "--buffer", str(buffer_path),
    ])
    assert result.exit_code == 0
    assert "accepted_this_round=0" in result.output
    assert "rej_nov=1" in result.output
    assert len(buffer_path.read_text().splitlines()) == 1

    result = CliRunner().invoke(grow, [
        "--n", "0", "--backend", "mock", "--novelty-floor", "0.2999999999999999",
        "--buffer", str(buffer_path),
    ])
    assert result.exit_code != 0
    assert "novelty floor cannot be below 0.3" in result.output


def test_cli_finite_floor_preserves_operational_acceptance(tmp_path):
    """A finite conforming floor still admits independent low-similarity content."""
    from click.testing import CliRunner

    from plumb_curriculum.cli import grow

    buffer_path = tmp_path / "buffer.jsonl"
    _seed_one_buffer_file(buffer_path)
    result = CliRunner().invoke(grow, [
        "--n", "1", "--backend", "mock", "--base-seed", "2",
        "--novelty-floor", "0.3", "--novelty-metric", "legacy_max_type_content",
        "--buffer", str(buffer_path),
    ])
    assert result.exit_code == 0
    assert "accepted_this_round=1" in result.output
    assert "rej_nov=0" in result.output
    assert len(buffer_path.read_text().splitlines()) == 2


def test_nonfinite_task_payload_mutations_fail_closed_without_mutation_or_decimal_escape():
    finite_entries = ns.uniform_mock_entries(2)
    base = finite_entries[0]
    independent = finite_entries[1]
    buf = TaskBuffer([base])
    finite_before = {
        candidate: buf.novelty_candidate(independent.proposal, independent.task, candidate)
        for candidate in ns.CANDIDATES
    }
    assert all(0.0 <= value <= 1.0 for value in finite_before.values())
    assert finite_before["legacy_max_type_content"] == pytest.approx(0.84)
    assert finite_before["numeric_money_guard"] == pytest.approx(0.9961389961389961)

    for bad in (float("nan"), float("inf"), float("-inf")):
        mutated = independent.task.model_copy(deep=True)
        mutated.payapp.completed_stored = bad
        for candidate in ns.CANDIDATES:
            assert buf.novelty_candidate(independent.proposal, mutated, candidate) == 0.0
        assert mutated.payapp.completed_stored == bad or (
            math.isnan(bad) and math.isnan(mutated.payapp.completed_stored)
        )
        assert buf.money_content_duplicate(mutated) is True
        empty = TaskBuffer()
        assert empty.novelty_candidate(independent.proposal, mutated, "numeric_money_guard") == 0.0
        assert empty.content_similarity_max(mutated) == 1.0
        assert empty.numeric_content_similarity_max(mutated) == 1.0
        assert empty.money_content_duplicate(mutated) is True


def test_nonfinite_payload_in_every_task_money_field_class_fails_closed():
    base = _entry(72)
    probe = _entry(73)
    buf = TaskBuffer([base])
    targets = [
        lambda task, value: setattr(task.payapp, "completed_stored", value),
        lambda task, value: setattr(task.payapp.lines[0], "this_period", value),
        lambda task, value: setattr(task.context, "contract_sum", value),
        lambda task, value: setattr(task.context, "waiver_amount", value),
    ]
    for bad in (float("nan"), float("inf"), float("-inf")):
        for mutate in targets:
            mutated = probe.task.model_copy(deep=True)
            mutate(mutated, bad)
            assert buf.novelty_candidate(probe.proposal, mutated, "numeric_money_guard") == 0.0


def test_nonfinite_stored_buffer_entry_also_fails_closed():
    stored = _entry(74)
    probe = _entry(75)
    buf = TaskBuffer([stored])
    finite_value = buf.novelty_candidate(probe.proposal, probe.task, "numeric_money_guard")
    assert finite_value > ns.FLOOR
    stored.task.payapp.completed_stored = float("nan")
    assert buf.novelty_candidate(probe.proposal, probe.task, "numeric_money_guard") == 0.0
    assert buf.content_similarity_max(probe.task) == 1.0
    assert buf.numeric_content_similarity_max(probe.task) == 1.0
    assert buf.money_content_duplicate(probe.task) is True


def test_artifact_execution_order_controls_after_legacy_and_before_candidates(monkeypatch):
    first = _entry(80)
    second = _entry(81)
    uniform = [first]
    collapsed = [second]
    events: list[tuple[str, str, int]] = []

    def fake_filter(entries, candidate, floor=ns.FLOOR):
        events.append(("filter", candidate, id(entries)))
        return {"candidate": candidate, "n_accept": 0}

    def fake_controls():
        events.append(("controls", "", 0))
        return []

    def fake_ordering(entries):
        events.append(("ordering", "", id(entries)))
        return {}

    def fake_growth(candidate, anchor_path, target=58, max_attempts=2000):
        events.append(("dry_run", candidate, 0))
        return {"candidate": candidate}

    monkeypatch.setattr(ns, "load_tasks", lambda path: [])
    monkeypatch.setattr(ns, "uniform_mock_entries", lambda n, seed0=ns.UNIFORM_SEED0: uniform)
    monkeypatch.setattr(ns, "collapsed_naive_entries", lambda n, seed0=ns.COLLAPSED_SEED0: collapsed)
    monkeypatch.setattr(ns, "proposal_recovery_audit", lambda tasks: {"rows": []})
    monkeypatch.setattr(ns, "filter_buffer", fake_filter)
    monkeypatch.setattr(ns, "control_rows", fake_controls)
    monkeypatch.setattr(ns, "ordering_summary", fake_ordering)
    monkeypatch.setattr(ns, "simulate_clean_growth", fake_growth)

    result = ns.artifact()
    control_index = events.index(("controls", "", 0))
    precontrol_legacy = [
        i for i, event in enumerate(events[:control_index])
        if event[0] == "filter" and event[1] == "legacy_max_type_content"
    ]
    assert len(precontrol_legacy) == 2
    first_nonlegacy = next(
        i for i, event in enumerate(events)
        if event[0] == "filter" and event[1] != "legacy_max_type_content"
    )
    first_ordering = next(i for i, event in enumerate(events) if event[0] == "ordering")
    first_dry = next(i for i, event in enumerate(events) if event[0] == "dry_run")
    candidate_filter_end = max(
        i for i, event in enumerate(events[:first_ordering]) if event[0] == "filter"
    )
    assert control_index < first_nonlegacy
    assert first_nonlegacy < first_ordering
    assert candidate_filter_end < first_ordering
    assert first_ordering < first_dry
    postcontrol_candidates = [
        event[1] for event in events[control_index + 1:first_ordering]
        if event[0] == "filter"
    ]
    assert postcontrol_candidates == [candidate for candidate in ns.CANDIDATES for _ in range(2)]
    assert result["execution_order"] == [
        "load_inputs_and_construct_buffers",
        "decompose_legacy_rejections_before_controls",
        "evaluate_controls",
        "evaluate_candidate_buffer_comparisons_in_candidate_order",
        "compare_ordering_sensitivity",
        "dry_run_count_validation",
    ]


def test_accepted_and_all_row_statistics_are_separate_and_median_is_defined():
    accepted = _entry(90)
    rejected = _entry(91)
    measured = ns.filter_buffer([accepted, rejected], "legacy_max_type_content")
    assert measured["n_input"] == 2
    assert measured["n_accept"] == 1
    assert measured["all_row_novelty_min"] < ns.FLOOR
    assert measured["accepted_row_novelty_min"] == pytest.approx(1.0)
    assert measured["accepted_row_novelty_upper_median"] == pytest.approx(1.0)
    assert measured["accepted_row_novelty_conventional_median"] == pytest.approx(1.0)
    assert measured["novelty_min"] == measured["all_row_novelty_min"]
    assert measured["novelty_median"] == measured["all_row_novelty_upper_median"]
    assert measured["novelty_max"] == measured["all_row_novelty_max"]
    assert measured["novelty_summary_scope"] == "all_input_rows"
    assert "zero-based index len(values)//2" in measured["median_definitions"]["upper_median"]


def test_median_definitions_exactly():
    values = [0.4, 0.1, 0.3, 0.2]
    assert ns.upper_median(values) == pytest.approx(0.3)
    assert ns.conventional_median(values) == pytest.approx(0.25)
    assert ns.upper_median([0.2, 0.1, 0.4]) == pytest.approx(0.2)
    assert ns.conventional_median([0.2, 0.1, 0.4]) == pytest.approx(0.2)
    assert ns.upper_median([]) is None
    assert ns.conventional_median([]) is None
