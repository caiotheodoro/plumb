"""Scored rows carry the benchmark version; mixed versions are refused."""

import pytest

import plumb_forge
from plumb_forge.version import (
    BENCHMARK_VERSION,
    VERSION_KEY,
    BenchmarkVersionError,
    require_current,
    stamp,
)


def test_one_version_constant():
    assert plumb_forge.BENCHMARK_VERSION is BENCHMARK_VERSION == "0.2"
    assert VERSION_KEY == "benchmark_version"


def test_stamp_sets_the_current_version():
    assert stamp({"task_id": "a"}) == {"task_id": "a",
                                       "benchmark_version": BENCHMARK_VERSION}
    # a stale stamp is overwritten, never kept
    assert stamp({"benchmark_version": "0.1"})["benchmark_version"] == BENCHMARK_VERSION


def test_require_current_accepts_stamped_rows_and_counts_them():
    assert require_current([stamp({}), stamp({})], "x") == 2
    assert require_current([], "x") == 0


@pytest.mark.parametrize("bad, word", [
    ({"task_id": "a"}, "unstamped"),
    ({"task_id": "a", "benchmark_version": "0.1"}, "v0.1"),
    ({"task_id": "a", "benchmark_version": None}, "unstamped"),
])
def test_require_current_refuses_other_versions(bad, word):
    with pytest.raises(BenchmarkVersionError, match=word) as e:
        require_current([stamp({}), bad], "results.jsonl")
    assert "results.jsonl" in str(e.value) and "1/2" in str(e.value)
    assert isinstance(e.value, ValueError)
