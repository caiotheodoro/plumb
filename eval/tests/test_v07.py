from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from plumb_forge.generate import benchmark_tasks

from plumb_eval import v07

ROOT = Path(__file__).resolve().parents[2]


def test_seed_rule_is_deterministic_and_avoids_reserved():
    commit = "0123456789abcdef0123456789abcdef01234567"
    one = v07.seeds_for_commit(commit)
    two = v07.seeds_for_commit(commit)
    assert one == two
    assert len(one["eval"]) == 5
    for triple in one["eval"]:
        assert set(triple) == {"main", "position", "cue"}
        assert not (set(triple.values()) & v07.RESERVED)
    assert set(one["train"]) == {"tab", "text", "ornith-spec"}
    for triple in one["train"].values():
        assert set(triple) == {"main", "position", "cue"}


def test_seed_rule_skips_reserved_collision():
    commit = "0123456789abcdef0123456789abcdef01234567"
    first = v07.seeds_for_commit(commit)["eval"][0]
    reserved = set(v07.RESERVED) | set(first.values())
    moved = v07.seeds_for_commit(commit, reserved)["eval"][0]
    assert moved != first
    assert not (set(moved.values()) & reserved)


def test_power_arithmetic_matches_protocol_values():
    got = v07.power_summary()
    assert got["se0"] == pytest.approx(0.015051, abs=1e-6)
    assert got["sigma_d2"] == pytest.approx(0.2206, abs=1e-4)
    assert got["sigma_d"] == pytest.approx(0.4697, abs=1e-4)
    assert got["power_text_k5"] == pytest.approx(0.947, abs=0.001)
    assert got["power_tabular_k10"] == pytest.approx(0.968, abs=0.001)
    assert got["mde_n5000_k5"] == pytest.approx(0.0275, abs=1e-4)


def test_ornith_spec_preserves_mix_and_extra_draws():
    specs = benchmark_tasks(4246, 8, 307, cue_seed=408, cue_version="0.5")
    seeds = {"main": 123456, "position": 234567, "cue": 345678}
    out = v07.ornith_spec_tasks(specs, seeds, extra=5, cue_version="0.5")
    again = v07.ornith_spec_tasks(specs, seeds, extra=5, cue_version="0.5")
    assert len(out) == len(specs) + 5
    assert [t.model_dump(mode="json") for t in out] == [t.model_dump(mode="json") for t in again]
    # The five extras reproducibly duplicate positions in the source list.
    pick_positions = [7, 7, 3, 0, 3]
    for redrawn, source_i in zip(out[len(specs):], pick_positions, strict=True):
        src = specs[source_i]
        assert sorted(
            {e.type for e in redrawn.expected.exceptions}, key=lambda x: x.value
        ) == sorted({e.type for e in src.expected.exceptions}, key=lambda x: x.value)
        assert redrawn.difficulty == src.difficulty
        assert redrawn.context.state == src.context.state


def test_ornith_spec_uses_the_v07_generator_spec_by_default():
    specs = benchmark_tasks(4246, 1, 307, cue_seed=408, cue_version="0.5")
    out = v07.ornith_spec_tasks(specs, {"main": 1, "position": 2, "cue": 3})
    assert len(out) == 1
    assert out[0].benchmark_version == "0.7"
    assert sorted({e.type for e in out[0].expected.exceptions}, key=lambda x: x.value) == \
        sorted({e.type for e in specs[0].expected.exceptions}, key=lambda x: x.value)
    assert out[0].difficulty == specs[0].difficulty
    assert out[0].context.state == specs[0].context.state


def test_freeze_payload_validation_fails_closed_without_owner_inputs():
    payload = {"schema": "plumb.v07_freeze/1", "protocol_version": "PLUMB-V07-CONFIRM"}
    errors = v07.validate_freeze_payload(payload)
    assert "resource_caps.instance_hours_cap is an owner decision and is absent" in errors
    assert "ornith_source revision/sha256 are unavailable" in errors
    assert "missing arms" in errors


def test_cli_refuses_real_measurement_modes():
    script = ROOT / "eval" / "scripts" / "v07.py"
    for args in (["data"], ["report"], ["report", "--check"]):
        proc = subprocess.run(
            [sys.executable, str(script), *args], text=True, capture_output=True, check=False
        )
        assert proc.returncode == 2
        assert "REFUSED" in proc.stderr


def test_cli_validates_synthetic_freeze_payload(tmp_path):
    payload = {
        "schema": "plumb.v07_freeze/1",
        "protocol_version": "PLUMB-V07-CONFIRM",
        "benchmark_version": "0.7",
        "seed_rule": {"sha256": "x"},
        "reserved_seeds": sorted(v07.RESERVED),
        "sample_plan": {},
        "arms": {"primary": list(v07.PRIMARY_ARMS)},
        "floors": list(v07.FLOOR_NAMES),
        "binding_floor_rule": "argmax pooled verdict accuracy, severity-weighted recall tie-break",
        "ceilings": ["rule_program", "oracle"],
        "recipes": {},
        "ornith_source": {"repo": "example", "revision": "r", "sha256": "s"},
        "power_assumptions": {},
        "pre_registered_readings": [],
        "stop_rules_sha256": "x",
        "resource_caps": {"instance_type": "g5.xlarge", "instance_hours_cap": 1},
        "deviations": [],
    }
    src = tmp_path / "payload.json"
    out = tmp_path / "freeze.json"
    src.write_text(json.dumps(payload))
    proc = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "scripts" / "v07.py"), "freeze", "--payload", str(src), "--out", str(out)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(out.read_text()) == payload
