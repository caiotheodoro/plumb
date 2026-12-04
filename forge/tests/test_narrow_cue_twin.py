"""Benchmark v0.5: the narrow-band cue twin (docs/DECISIONS.md R15, C)."""

import pytest

from plumb_forge.generate import CUE_BANDS, benchmark_tasks
from plumb_forge.schema import ExceptionType as T
from plumb_forge.verify import verify_task
from plumb_forge.version import (
    CUE_TWIN_VERSION,
    KNOWN_VERSIONS,
    NARROW_CUE_TWIN_VERSION,
    task_rounding,
    tasks_version,
)

N = 80
CENT = 0.01


@pytest.fixture(scope="module")
def v04():
    return benchmark_tasks(4246, N, 307, cue_seed=408)


@pytest.fixture(scope="module")
def v05():
    return benchmark_tasks(4246, N, 307, cue_seed=408,
                           cue_version=NARROW_CUE_TWIN_VERSION)


def _types(t):
    return sorted(e.type.value for e in t.expected.exceptions)


def test_version_is_stamped_and_known(v04, v05):
    assert NARROW_CUE_TWIN_VERSION == "0.5" in KNOWN_VERSIONS
    assert tasks_version(v05) == "0.5" and tasks_version(v04) == CUE_TWIN_VERSION
    assert task_rounding(v05[0]) == "decimal"
    assert all(t.cue_seed == 408 and t.position_seed == 307 for t in v05)


def test_default_cue_version_is_still_v04(v04):
    again = benchmark_tasks(4246, 10, 307, cue_seed=408)
    assert [t.model_dump_json() for t in again] == [
        t.model_dump_json() for t in v04[:10]]
    assert CUE_BANDS[CUE_TWIN_VERSION] == (0.70, 0.29, 1.01, 0.14, 0.25, 0.80, 0.19)


def test_same_ids_and_gold_types_as_v04(v04, v05):
    assert [t.task_id for t in v05] == [t.task_id for t in v04]
    assert [_types(t) for t in v05] == [_types(t) for t in v04]
    assert [len(t.context.change_orders) for t in v05] == [
        len(t.context.change_orders) for t in v04]
    # the schedule and summary are untouched by the cue mode
    assert [t.payapp for t in v05] == [t.payapp for t in v04]


def test_stored_gold_is_the_oracle(v05):
    assert all(t.expected == verify_task(t) for t in v05)


def test_change_order_gap_is_within_five_percent(v05):
    seen_clean = seen_inj = 0
    for t in v05:
        over = [co for co in t.context.change_orders
                if co.applied_amount > co.approved_amount]
        if T.CO_EXCEEDED.value in _types(t):
            assert over
            seen_inj += 1
        else:
            assert not over
        for co in t.context.change_orders:
            r = co.applied_amount / co.approved_amount
            if co in over:
                assert co.applied_amount >= round(co.approved_amount + CENT, 2)
                assert r <= 1.05 + 1e-6 or co.applied_amount == round(
                    co.approved_amount + CENT, 2)
            else:
                seen_clean += 1
                assert 0.95 - 1e-6 <= r <= 1.0
    assert seen_clean and seen_inj


def test_waiver_gap_is_within_five_percent(v05):
    seen_clean = seen_inj = 0
    for t in v05:
        due, w = t.payapp.current_due, t.context.waiver_amount
        if T.WAIVER_MISSING.value in _types(t):
            seen_inj += 1
            assert w <= round(due - CENT, 2)
            assert w >= due * 0.95 - CENT
        else:
            seen_clean += 1
            assert w >= due
            assert w <= due + CENT + abs(due) * 0.05 + CENT
    assert seen_clean and seen_inj


def test_v04_bands_are_wider_than_v05(v04, v05):
    def spread(tasks):
        return max(abs(co.applied_amount / co.approved_amount - 1)
                   for t in tasks for co in t.context.change_orders)
    assert spread(v05) <= 0.05 + 1e-6 < spread(v04)


def test_unknown_cue_version_is_refused():
    with pytest.raises(ValueError):
        benchmark_tasks(4246, 1, 307, cue_seed=408, cue_version="0.6")
