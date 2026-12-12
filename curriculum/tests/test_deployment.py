"""Deployment-anchored curriculum reward (the D-term fix)."""

from __future__ import annotations

import pytest
from plumb_forge.schema import ExceptionType

from plumb_curriculum.deployment import DeploymentProfile
from plumb_curriculum.reward import render as render_proposal
from plumb_curriculum.schema import Proposal


def _profile(tmp_path, n=30, varied: bool = True) -> DeploymentProfile:
    p = tmp_path / "bench.jsonl"
    with open(p, "w") as f:
        for i in range(n):
            inj = [ExceptionType.MATH_ERROR] if i % 3 else []
            difficulty = (0.2 + 0.6 * (i / max(1, n - 1))) if varied else 0.5
            t = render_proposal(Proposal(seed=1000 + i, injections=inj,
                                         n_exceptions=len(inj), difficulty=difficulty))
            assert t is not None
            f.write(t.model_dump_json() + "\n")
    return DeploymentProfile.from_benchmark_jsonl(str(p))


def test_profile_marginals(tmp_path):
    prof = _profile(tmp_path)
    assert prof.n == 30
    assert 0.2 <= prof.difficulty_mean <= 0.8
    assert prof.count_marginal.get(0, 0) == pytest.approx(1 / 3, abs=0.05)


def test_difficulty_match_peaks_at_mean(tmp_path):
    prof = _profile(tmp_path)
    assert prof.difficulty_std > 0
    assert prof.difficulty_match(prof.difficulty_mean) == pytest.approx(1.0)
    far = prof.difficulty_match(prof.difficulty_mean + 3 * prof.difficulty_std)
    assert far < 0.05


def test_count_match_prefers_benchmark_mix(tmp_path):
    prof = _profile(tmp_path)
    # benchmark is ~1/3 PASS, ~2/3 single
    assert prof.count_match(0) > prof.count_match(2) or prof.count_marginal.get(2, 0) > 0.5


def test_match_multiplies_terms(tmp_path):
    prof = _profile(tmp_path)
    p_mid = Proposal(seed=1, injections=[ExceptionType.MATH_ERROR], n_exceptions=1,
                     difficulty=prof.difficulty_mean)
    p_far = Proposal(seed=2, injections=[ExceptionType.MATH_ERROR], n_exceptions=1,
                     difficulty=min(0.99, prof.difficulty_mean + 4 * prof.difficulty_std))
    assert prof.match(p_mid) > prof.match(p_far)
    assert 0.0 <= prof.match(p_mid) <= 1.0


def test_from_jsonl_alias(tmp_path):
    p = tmp_path / "train.jsonl"
    t = render_proposal(Proposal(seed=1, injections=[], n_exceptions=0, difficulty=0.4))
    p.write_text(t.model_dump_json() + "\n")
    a = DeploymentProfile.from_jsonl(str(p))
    b = DeploymentProfile.from_benchmark_jsonl(str(p))
    assert a.n == b.n == 1
    assert a.count_marginal[0] == 1.0


def test_count_match_is_target_marginal(tmp_path):
    """Common deployment classes score higher than absent ones (not vs uniform)."""
    prof = _profile(tmp_path)
    # ~1/3 PASS, ~2/3 single, ~0 double
    assert prof.count_match(1) > prof.count_match(2)
    assert prof.count_match(0) > prof.count_match(2)


def test_mix_feasible_empty_buffer_accepts(tmp_path):
    from plumb_curriculum.buffer import TaskBuffer
    prof = _profile(tmp_path)
    p = Proposal(seed=1, injections=[ExceptionType.MATH_ERROR], n_exceptions=1,
                 difficulty=0.5)
    assert prof.mix_feasible(TaskBuffer(), p) is True


def test_mix_feasible_warmup_does_not_deadlock_after_one(tmp_path):
    """A single accept is 100% of that class; warmup must still allow another."""
    from plumb_curriculum.buffer import BufferEntry, TaskBuffer
    prof = _profile(tmp_path)
    buf = TaskBuffer()
    p1 = Proposal(seed=1, injections=[ExceptionType.MATH_ERROR], n_exceptions=1,
                  difficulty=0.5)
    t = render_proposal(p1)
    assert t is not None
    buf.add(BufferEntry(proposal=p1, task=t))
    p2 = Proposal(seed=2, injections=[ExceptionType.MATH_ERROR], n_exceptions=1,
                  difficulty=0.5)
    assert prof.mix_feasible(buf, p2) is True


def test_mix_feasible_enforces_after_warmup(tmp_path):
    from plumb_curriculum.buffer import BufferEntry, TaskBuffer
    prof = _profile(tmp_path)
    buf = TaskBuffer()
    for i in range(6):
        p = Proposal(seed=8000 + i, injections=[ExceptionType.MATH_ERROR],
                     n_exceptions=1, difficulty=0.5)
        t = render_proposal(p)
        assert t is not None
        buf.add(BufferEntry(proposal=p, task=t))
    over = Proposal(seed=9000, injections=[ExceptionType.MATH_ERROR],
                    n_exceptions=1, difficulty=0.5)
    under = Proposal(seed=9001, injections=[], n_exceptions=0, difficulty=0.25)
    assert prof.mix_feasible(buf, over) is False
    assert prof.mix_feasible(buf, under) is True
    hint = prof.mix_hint(buf)
    assert "PASS" in hint
    fill = prof.deficit_proposal(buf, seed=12345)
    assert fill is not None
    assert prof.mix_feasible(buf, fill) is True
    assert len(fill.injections) != 1  # singles are over quota after warmup


def test_mix_feasible_rejects_over_quota_doubles(tmp_path):
    from plumb_curriculum.buffer import BufferEntry, TaskBuffer
    prof = _profile(tmp_path)  # ~0% double in the prior
    buf = TaskBuffer()
    for i in range(6):
        inj = [ExceptionType.MATH_ERROR, ExceptionType.OVERPAYMENT]
        t = render_proposal(Proposal(seed=8000 + i, injections=inj,
                                     n_exceptions=2, difficulty=0.8))
        assert t is not None
        buf.add(BufferEntry(
            proposal=Proposal(seed=8000 + i, injections=inj, n_exceptions=2,
                              difficulty=0.8),
            task=t))
    over = Proposal(seed=9000, injections=[ExceptionType.MATH_ERROR,
                                           ExceptionType.OVERPAYMENT],
                    n_exceptions=2, difficulty=0.8)
    under = Proposal(seed=9001, injections=[], n_exceptions=0, difficulty=0.3)
    assert prof.mix_feasible(buf, over) is False
    assert prof.mix_feasible(buf, under) is True


def test_grow_anchor_option(tmp_path):
    from click.testing import CliRunner

    from plumb_curriculum.cli import cli
    bench = tmp_path / "train.jsonl"
    with open(bench, "w") as f:
        for i in range(20):
            t = render_proposal(Proposal(seed=2000 + i, injections=[ExceptionType.MATH_ERROR],
                                         n_exceptions=1, difficulty=0.5))
            assert t is not None
            f.write(t.model_dump_json() + "\n")
    runner = CliRunner()
    buf = str(tmp_path / "buf.jsonl")
    res = runner.invoke(cli, ["grow", "--n", "10", "--backend", "mock",
                              "--base-seed", "70000", "--buffer", buf,
                              "--anchor", str(bench)])
    assert res.exit_code == 0, res.output
    assert "anchor profile" in res.output
    low = res.output.lower()
    assert "held-out" not in low
    assert "seed-777" not in low
    assert "benchmark you will be scored" not in low
    assert "train" in low or "deployment" in low
    assert "M=" in res.output or "mix=" in res.output
    with open(buf) as f:
        n = sum(1 for ln in f if ln.strip())
    assert n > 0


def test_grow_anchor_fills_more_than_one_task(tmp_path):
    """Under-representation mix rule must not deadlock after the first accept."""
    from click.testing import CliRunner

    from plumb_curriculum.cli import cli
    prior = tmp_path / "train.jsonl"
    with open(prior, "w") as f:
        for i in range(30):
            inj = [ExceptionType.MATH_ERROR] if i % 3 else []
            t = render_proposal(Proposal(seed=3000 + i, injections=inj,
                                         n_exceptions=len(inj),
                                         difficulty=0.2 + 0.6 * (i / 29)))
            assert t is not None
            f.write(t.model_dump_json() + "\n")
    runner = CliRunner()
    buf = str(tmp_path / "buf.jsonl")
    res = runner.invoke(cli, ["grow", "--n", "40", "--backend", "mock",
                              "--base-seed", "80000", "--buffer", buf,
                              "--anchor", str(prior), "--novelty-floor", "0.3"])
    assert res.exit_code == 0, res.output
    with open(buf) as f:
        n = sum(1 for ln in f if ln.strip())
    assert n >= 8, res.output


def test_grow_novelty_floor_rejects_near_duplicates(tmp_path):
    from click.testing import CliRunner

    from plumb_curriculum.cli import cli
    runner = CliRunner()
    buf = str(tmp_path / "buf.jsonl")
    res = runner.invoke(cli, ["grow", "--n", "25", "--backend", "mock",
                              "--base-seed", "1", "--buffer", buf,
                              "--novelty-floor", "0.9",
                              "--novelty-metric", "legacy_max_type_content"])
    assert res.exit_code == 0, res.output
    with open(buf) as f:
        n_high = sum(1 for ln in f if ln.strip())
    buf2 = str(tmp_path / "buf2.jsonl")
    res2 = runner.invoke(cli, ["grow", "--n", "25", "--backend", "mock",
                               "--base-seed", "1", "--buffer", buf2,
                               "--novelty-floor", "0.3",
                               "--novelty-metric", "legacy_max_type_content"])
    assert res2.exit_code == 0, res2.output
    with open(buf2) as f:
        n_low = sum(1 for ln in f if ln.strip())
    assert n_high < n_low


def test_grow_error_profile_option(tmp_path):
    import json

    from click.testing import CliRunner

    from plumb_curriculum.cli import cli
    prof = tmp_path / "err.json"
    prof.write_text(json.dumps({"by_count": {"0": 0.9, "1": 0.2, "2": 0.1}, "default": 0.5}))
    runner = CliRunner()
    buf = str(tmp_path / "buf.jsonl")
    res = runner.invoke(cli, ["grow", "--n", "8", "--backend", "mock",
                              "--base-seed", "40000", "--buffer", buf,
                              "--novelty-floor", "0.3",
                              "--error-profile", str(prof)])
    assert res.exit_code == 0, res.output
    with open(buf) as f:
        assert sum(1 for ln in f if ln.strip()) > 0
