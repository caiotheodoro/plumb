"""Benchmark v0.4: the cue twin of v0.3 and the decimal retainage rule
(docs/DECISIONS.md R13)."""

import random

import pytest

from plumb_forge.generate import benchmark_tasks, task
from plumb_forge.schema import ExceptionType as T
from plumb_forge.schema import Task
from plumb_forge.verify import retainage_due, verify, verify_task
from plumb_forge.version import (
    CUE_TWIN_VERSION,
    POSITION_TWIN_VERSION,
    BenchmarkVersionError,
    task_rounding,
    tasks_version,
)

N = 120


@pytest.fixture(scope="module")
def v03():
    return benchmark_tasks(777, N, 303)


@pytest.fixture(scope="module")
def v04():
    return benchmark_tasks(777, N, 303, cue_seed=404)


def _types(t):
    return sorted(e.type.value for e in t.expected.exceptions)


def test_half_cent_tie_rounds_up_in_decimal_and_down_in_float():
    # 2.30 x 5% is 0.115 on paper; the binary product sits just under it.
    assert retainage_due(2.3, 0.05, "decimal") == 0.12
    assert retainage_due(2.3, 0.05, "float") == round(2.3 * 0.05, 2) == 0.11
    with pytest.raises(ValueError):
        retainage_due(1.0, 0.1, "bankers")


def test_rounding_rule_is_a_property_of_the_version(v03, v04):
    assert task_rounding(v03[0]) == "float"
    assert task_rounding(v04[0]) == "decimal"
    assert tasks_version(v03) == POSITION_TWIN_VERSION
    assert tasks_version(v04) == CUE_TWIN_VERSION
    with pytest.raises(BenchmarkVersionError):
        tasks_version([v03[0], v04[0]])


def test_v04_is_a_twin_of_v03(v03, v04):
    assert [t.task_id for t in v03] == [t.task_id for t in v04]
    assert [_types(t) for t in v03] == [_types(t) for t in v04]
    assert [t.payapp.lines for t in v03] == [t.payapp.lines for t in v04]
    assert all(t.cue_seed == 404 and t.position_seed == 303 for t in v04)
    assert all(t.cue_seed is None for t in v03)


def test_v03_bytes_do_not_carry_the_new_field(v03):
    assert '"cue_seed"' not in v03[0].model_dump_json()
    again = Task.model_validate_json(v03[0].model_dump_json())
    assert again == v03[0]


def test_v04_round_trips_and_stored_gold_is_the_versioned_oracle(v04):
    for t in v04:
        assert Task.model_validate_json(t.model_dump_json()) == t
        assert verify_task(t) == t.expected
        assert verify(t.payapp, t.context, "decimal") == t.expected


def test_every_v04_form_has_an_applied_change_order(v04):
    for t in v04:
        assert all(co.applied_amount > 0 for co in t.context.change_orders)
        exceeded = any(co.applied_amount > co.approved_amount + 0.005
                       for co in t.context.change_orders)
        assert exceeded == (T.CO_EXCEEDED.value in _types(t))
    assert any(len(t.context.change_orders) == 2 for t in v04)


def test_v04_waiver_is_not_a_presence_cue(v04):
    clean = [t for t in v04 if T.WAIVER_MISSING.value not in _types(t)]
    differs = sum(t.context.waiver_amount != t.payapp.current_due for t in clean)
    # v0.3: 0 of them differ. v0.4: about nine in ten do.
    assert differs / len(clean) > 0.75
    for t in clean:
        assert t.context.waiver_amount >= t.payapp.current_due
    for t in v04:
        if T.WAIVER_MISSING.value in _types(t):
            assert t.context.waiver_amount < t.payapp.current_due


def test_v03_presence_cues_are_perfect_which_is_the_defect(v03):
    for t in v03:
        assert (any(co.applied_amount != 0 for co in t.context.change_orders)
                == (T.CO_EXCEEDED.value in _types(t)))
        assert ((t.context.waiver_amount != t.payapp.current_due)
                == (T.WAIVER_MISSING.value in _types(t)))


def test_cue_mode_needs_the_position_mode():
    with pytest.raises(ValueError):
        task(random.Random(1), 1, cue_rng=random.Random(2), cue_seed=2)
    with pytest.raises(ValueError):
        task(random.Random(1), 1, position_rng=random.Random(3),
             position_seed=3, cue_rng=random.Random(2))
