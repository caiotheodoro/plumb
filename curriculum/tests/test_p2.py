"""P2 export/grow: curriculum -> forge Task JSONL + contamination audit."""

from __future__ import annotations

import json

from click.testing import CliRunner
from plumb_forge.schema import ExceptionType, Task

from plumb_curriculum.buffer import BufferEntry
from plumb_curriculum.cli import cli
from plumb_curriculum.reward import render
from plumb_curriculum.schema import Proposal


def _buffer(tmp_path, n=4) -> str:
    entries = []
    for i in range(n):
        p = Proposal(seed=500 + i, injections=[ExceptionType.MATH_ERROR],
                     n_exceptions=1, difficulty=0.5)
        t = render(p)
        assert t is not None
        entries.append(BufferEntry(proposal=p, task=t))
    path = str(tmp_path / "buf.jsonl")
    with open(path, "w") as f:
        for e in entries:
            f.write(e.model_dump_json() + "\n")
    return path


def _benchmark(tmp_path) -> str:
    # one benchmark task from a distinct seed, marked partition=benchmark
    p = Proposal(seed=999_999, injections=[ExceptionType.DOUBLE_COUNT],
                 n_exceptions=1, difficulty=0.5)
    t = render(p)
    assert t is not None
    t.partition = "benchmark"
    path = str(tmp_path / "bench.jsonl")
    with open(path, "w") as f:
        f.write(t.model_dump_json() + "\n")
    return path


def test_export_no_leak(tmp_path):
    runner = CliRunner()
    out = str(tmp_path / "ornith-train.jsonl")
    res = runner.invoke(cli, ["export",
                              "--ornith-buffer", _buffer(tmp_path),
                              "--benchmark", _benchmark(tmp_path),
                              "--out", out])
    assert res.exit_code == 0, res.output
    assert "leak vs benchmark: 0" in res.output
    tasks = [Task.model_validate_json(ln) for ln in open(out) if ln.strip()]
    assert len(tasks) == 4
    assert all(t.partition == "train" for t in tasks)


def test_export_detects_exact_leak(tmp_path):
    runner = CliRunner()
    # put the benchmark task into the buffer too -> must refuse with exit 2
    p = Proposal(seed=999_999, injections=[ExceptionType.DOUBLE_COUNT],
                 n_exceptions=1, difficulty=0.5)
    t = render(p)
    assert t is not None
    t.partition = "train"
    leaked = str(tmp_path / "buf.jsonl")
    with open(leaked, "w") as f:
        f.write(BufferEntry(proposal=p, task=t).model_dump_json() + "\n")
    res = runner.invoke(cli, ["export", "--ornith-buffer", leaked,
                              "--benchmark", _benchmark(tmp_path),
                              "--out", str(tmp_path / "x.jsonl")])
    assert res.exit_code == 2
    assert "EXACT LEAK" in res.output


def test_grow_mock(tmp_path):
    runner = CliRunner()
    buf = str(tmp_path / "buf.jsonl")
    res = runner.invoke(cli, ["grow", "--n", "5", "--backend", "mock",
                              "--base-seed", "60000", "--buffer", buf])
    assert res.exit_code == 0, res.output
    with open(buf) as f:
        n = sum(1 for ln in f if ln.strip())
    assert n > 0
    first = json.loads(open(buf).readline())
    assert "proposal" in first and "task" in first
