"""Position mode: benchmark v0.2 is unchanged, and v0.3 is a pure position
twin of it (same tasks, same gold types, different injection lines)."""

import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from plumb_forge import contamination
from plumb_forge.generate import benchmark_tasks, task
from plumb_forge.schema import ExceptionType, Task
from plumb_forge.verify import verify
from plumb_forge.version import (
    BENCHMARK_VERSION,
    KNOWN_VERSIONS,
    POSITION_TWIN_VERSION,
    BenchmarkVersionError,
    require_current,
    stamp,
    task_version,
    tasks_version,
)

ROOT = Path(__file__).resolve().parents[2]
COMMITTED = json.loads((ROOT / "docs" / "FLOORS.json").read_text())
N = COMMITTED["prefix"]["n"]
SEED = COMMITTED["benchmark"]["seed"]
POS = COMMITTED["v0.3"]["benchmark"]["position_seed"]
LINE_TYPES = {ExceptionType.MATH_ERROR, ExceptionType.OVERPAYMENT,
              ExceptionType.PERCENT_OVERSTATED}


def _digest(tasks):
    import hashlib
    # recomputed from the fields, not read from the stored `signature`
    assert all(t.signature == contamination.signature_of(t) for t in tasks)
    return hashlib.sha256("".join(
        contamination.signature_of(t) for t in tasks).encode()).hexdigest()


@pytest.fixture(scope="module")
def fixed():
    return benchmark_tasks(SEED, N)


@pytest.fixture(scope="module")
def twin():
    return benchmark_tasks(SEED, N, POS)


def test_v02_content_is_unchanged_by_the_position_mode(fixed):
    """The digest was committed before the position mode existed (7dd4a80)
    and has not been edited: same value in the v0.2 block of FLOORS.json."""
    assert _digest(fixed) == COMMITTED["prefix"]["signature_digest_sha256"]
    assert COMMITTED["benchmark"]["signature_digest_sha256"] == (
        "c14a92a86b6b70de5a841ae3a25b17b4e8beef732bed3f5e122945eba1e65daa")
    assert COMMITTED["benchmark"]["image_digest_sha256"] == (
        "2f9d4c4aa624c29919ac750726b75609223e404acb976b7117a6970a950472ae")


def test_v02_tasks_serialize_without_the_new_provenance_keys(fixed):
    """Byte identity of the v0.2 task file depends on this."""
    d = json.loads(fixed[0].model_dump_json())
    assert "benchmark_version" not in d and "position_seed" not in d
    assert fixed[0].benchmark_version is None and task_version(fixed[0]) == "0.2"
    assert Task.model_validate_json(fixed[0].model_dump_json()) == fixed[0]


def test_twin_is_stamped_and_round_trips(twin):
    d = json.loads(twin[0].model_dump_json())
    assert d["benchmark_version"] == POSITION_TWIN_VERSION == "0.3"
    assert d["position_seed"] == POS
    assert Task.model_validate_json(twin[0].model_dump_json()) == twin[0]
    assert _digest(twin) == COMMITTED["v0.3"]["prefix"]["signature_digest_sha256"]


def test_twin_has_the_same_tasks_and_the_same_gold_types(fixed, twin):
    assert [t.task_id for t in fixed] == [t.task_id for t in twin]
    for a, b in zip(fixed, twin, strict=False):
        assert Counter(e.type for e in a.expected.exceptions) == \
            Counter(e.type for e in b.expected.exceptions)
        assert a.expected.verdict == b.expected.verdict
        assert (a.difficulty, a.context.state, a.seed) == \
            (b.difficulty, b.context.state, b.seed)
        assert len(a.payapp.lines) == len(b.payapp.lines)
        # Totals are NOT asserted equal: duplicating or overstating a
        # different line changes the sums that derive from it.
    assert any(contamination.signature_of(a) != contamination.signature_of(b)
               for a, b in zip(fixed, twin, strict=False))


def test_twin_gold_is_the_oracle_verdict(twin):
    assert all(t.expected == verify(t.payapp, t.context) for t in twin)


def _share(tasks):
    hit = tot = 0
    for t in tasks:
        for e in t.expected.exceptions:
            m = re.match(r"G703 line (\d+)", e.citation)
            if e.type in LINE_TYPES and m:
                tot += 1
                hit += int(m.group(1)) in (1, len(t.payapp.lines))
    return hit / tot


def test_twin_removes_the_first_or_last_line_concentration(fixed, twin):
    assert _share(fixed) > 0.95
    assert _share(twin) < 0.45
    assert COMMITTED["line_level_gold_on_first_or_last_line"]["share"] > 0.95
    assert COMMITTED["v0.3"]["line_level_gold_on_first_or_last_line"]["share"] < 0.45


def test_position_arguments_go_together():
    with pytest.raises(ValueError, match="together"):
        task(random.Random(1), 1, position_rng=random.Random(2))
    with pytest.raises(ValueError, match="together"):
        task(random.Random(1), 1, position_seed=2)


def test_stamp_and_require_take_an_explicit_version():
    assert KNOWN_VERSIONS == ("0.2", "0.3", "0.4", "0.5", "0.6", "0.7")  # 0.7: trade-name fix twin
    assert stamp({}, "0.3") == {"benchmark_version": "0.3"}
    assert require_current([stamp({}, "0.3")], "x", "0.3") == 1
    with pytest.raises(BenchmarkVersionError, match="v0.3"):
        require_current([stamp({}, "0.3")], "x")          # default is 0.2
    with pytest.raises(BenchmarkVersionError, match="v0.2"):
        require_current([stamp({})], "x", "0.3")
    with pytest.raises(BenchmarkVersionError, match="unknown"):
        stamp({}, "0.9")


def test_a_file_mixing_versions_is_refused(fixed, twin):
    assert tasks_version(fixed) == BENCHMARK_VERSION
    assert tasks_version(twin) == POSITION_TWIN_VERSION
    with pytest.raises(BenchmarkVersionError, match="several"):
        tasks_version(fixed[:2] + twin[:2], "mixed.jsonl")
