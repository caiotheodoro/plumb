"""End-to-end pipeline: propose (mock) -> render -> V*D*N -> records -> report."""

from __future__ import annotations

import json
import os

from click.testing import CliRunner

from plumb_curriculum.cli import cli
from plumb_curriculum.schema import CurriculumRecord


def _read_records(path: str) -> list[CurriculumRecord]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(CurriculumRecord.model_validate_json(line))
    return out


def test_propose_mock_end_to_end(tmp_path):
    runner = CliRunner()
    out = str(tmp_path / "curriculum.jsonl")
    buf = str(tmp_path / "buffer.jsonl")
    res = runner.invoke(cli, [
        "propose", "--n", "30", "--backend", "mock",
        "--policy", "linear", "--rollouts", "8",
        "--out", out, "--buffer", buf,
    ])
    assert res.exit_code == 0, res.output
    records = _read_records(out)
    assert len(records) == 30
    accepted = [r for r in records if r.valid and r.reward > 0]
    assert accepted, "mock proposer should accept some tasks under linear policy"
    assert os.path.exists(buf)
    # buffer must be BufferEntry JSONL with a concrete task + signature
    with open(buf) as f:
        first = json.loads(f.readline())
    assert "proposal" in first and "task" in first
    assert "signature" in first["task"]


def test_propose_records_are_deterministic(tmp_path):
    runner = CliRunner()
    paths = []
    for name in ("a", "b"):
        out = str(tmp_path / f"{name}.jsonl")
        res = runner.invoke(cli, ["propose", "--n", "10", "--backend", "mock",
                                  "--base-seed", "9000", "--out", out,
                                  "--buffer", str(tmp_path / f"{name}.buf")])
        assert res.exit_code == 0
        paths.append(out)
    r1, r2 = _read_records(paths[0]), _read_records(paths[1])
    assert [r.model_dump() for r in r1] == [r.model_dump() for r in r2]


def test_report(tmp_path):
    runner = CliRunner()
    out = str(tmp_path / "curriculum.jsonl")
    assert runner.invoke(cli, ["propose", "--n", "10", "--backend", "mock",
                               "--out", out, "--buffer", str(tmp_path / "b.jsonl")]).exit_code == 0
    res = runner.invoke(cli, ["report", "--in-file", out])
    assert res.exit_code == 0
    assert "valid_rate" in res.output


def test_sweep_mock(tmp_path):
    runner = CliRunner()
    out = str(tmp_path / "curriculum.jsonl")
    res = runner.invoke(cli, ["sweep", "--rounds", "2", "--n", "10", "--backend", "mock",
                              "--policy", "linear",
                              "--out", out, "--buffer", str(tmp_path / "b.jsonl")])
    assert res.exit_code == 0, res.output
    assert "round 1/2" in res.output and "round 2/2" in res.output
    assert len(_read_records(out)) == 20
