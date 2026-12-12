"""CLI: propose, sweep, report for the Ornith-1.5 curriculum engine.

  propose  one round of proposer -> render -> V*D*N score -> records
  sweep    iterative Ornith-style loop (propose -> filter -> buffer -> next)
  report   summary stats over a records JSONL

Example (offline, mock baseline):
  uv run python -m plumb_curriculum.cli propose --backend mock --n 40
  uv run python -m plumb_curriculum.cli report --in data/curriculum.jsonl

Example (live, stand-in via local Ollama):
  uv run python -m plumb_curriculum.cli propose --backend ollama --model qwen3:8b
"""

from __future__ import annotations

import math
import os

import click

from . import policies
from .buffer import BufferEntry, TaskBuffer
from .proposer import make_proposer
from .reward import frontier_reward, novelty_reward, render, validity_reward
from .schema import CurriculumRecord, Proposal


def _dump(path: str, records: list[CurriculumRecord]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")


def _load_records(path: str) -> list[CurriculumRecord]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(CurriculumRecord.model_validate_json(line))
    return out


def _load_buffer(path: str) -> TaskBuffer:
    """Buffer is a JSONL of BufferEntry {proposal, task} (needed for parameter-
    level novelty and solved-task history)."""
    if not path or not os.path.exists(path):
        return TaskBuffer()
    entries = []
    with open(path) as f:
        for line in f:
            if line.strip():
                entries.append(BufferEntry.model_validate_json(line))
    return TaskBuffer(entries)


def _dump_entries(path: str, buffer: TaskBuffer) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for e in buffer.records():
            f.write(e.model_dump_json() + "\n")


def _history_from(buffer: TaskBuffer, limit: int = 12) -> list[dict]:
    out = []
    for e in buffer.records()[-limit:]:
        out.append({
            "signature": e.task.signature,
            "difficulty": e.task.difficulty,
            "types": [t.value for t in e.proposal.injections],
        })
    return out


def _recent_from(records: list[CurriculumRecord], limit: int = 8) -> list[dict]:
    return [
        {"difficulty": r.proposal.difficulty,
         "injections": [i.value for i in r.proposal.injections]}
        for r in records[-limit:]
    ]


@click.group()
def cli():
    pass


@cli.command()
@click.option("--n", default=40, help="number of proposals in this round")
@click.option("--backend", default="mock", help="mock|ollama|mlx|http")
@click.option("--model", default=None, help="backend model id (ollama/mlx/http)")
@click.option("--base-url", default=None, help="OpenAI-compatible base URL for http backend")
@click.option("--api-key", default="EMPTY", help="API key for http backend")
@click.option("--policy", default="linear", help="rollout policy: perfect|coin|linear|oracle")
@click.option("--rollouts", default=8, help="rollouts sampled per task for D")
@click.option("--base-seed", default=1000)
@click.option("--out", default="data/curriculum.jsonl")
@click.option("--buffer", default="data/buffer.jsonl", help="persisted accepted-task buffer")
def propose(n: int, backend: str, model: str | None, base_url: str | None,
            api_key: str, policy: str, rollouts: int, base_seed: int,
            out: str, buffer: str) -> None:
    """One proposer round: propose, render, gate (V), score (D, N), emit records."""
    proposer_kwargs: dict[str, object] = {}
    if model:
        proposer_kwargs["model"] = model
    if base_url:
        proposer_kwargs["base_url"] = base_url
    if backend == "http":
        proposer_kwargs["api_key"] = api_key
    proposer = make_proposer(backend, **proposer_kwargs)
    p_success = policies.POLICIES[policy]
    accepted = TaskBuffer(_load_buffer(buffer).records())
    history = _history_from(accepted)
    records: list[CurriculumRecord] = []
    for i in range(n):
        seed = base_seed + i
        try:
            proposal = proposer.propose(history, _recent_from(records), seed=seed)
        except Exception as e:  # backend failure -> record as invalid, keep going
            records.append(CurriculumRecord(
                proposal=Proposal(seed=seed, rationale=f"proposer error: {e}"),
                valid=False, frontier=0.0, novelty=0.0, reward=0.0))
            continue
        task = render(proposal)
        v = validity_reward(task)
        if v and task is not None:
            successes = policies.rollout_successes(task, p_success, rollouts, seed)
            d = frontier_reward(successes, rollouts)
            nn = novelty_reward(proposal, task, accepted)
            r = v * d * nn
            if r > 0:
                accepted.add(BufferEntry(proposal=proposal, task=task))
            rec = CurriculumRecord(
                proposal=proposal, valid=True, frontier=d, novelty=nn,
                reward=r, task_id=task.task_id, signature=task.signature,
                successes=successes, rollouts=rollouts)
        else:
            rec = CurriculumRecord(
                proposal=proposal, valid=False, frontier=0.0,
                novelty=1.0, reward=0.0)
        records.append(rec)
    _dump(out, records)
    _dump_entries(buffer, accepted)
    summary = _summarize(records)
    click.echo(f"wrote {n} records to {out}; buffer={len(accepted)}")
    click.echo(_fmt_summary(summary))


def _summarize(records: list[CurriculumRecord]) -> dict:
    n = len(records)
    if not n:
        return {}
    valid = [r for r in records if r.valid]
    keep = [r for r in records if r.reward > 0]
    return {
        "n": n,
        "valid_rate": len(valid) / n,
        "kept_rate": len(keep) / n,
        "mean_frontier": sum(r.frontier for r in valid) / len(valid) if valid else 0.0,
        "frontier_hit": sum(1 for r in valid if r.frontier >= 0.7) / len(valid) if valid else 0.0,
        "mean_novelty": sum(r.novelty for r in valid) / len(valid) if valid else 0.0,
        "novelty_pass": sum(1 for r in valid if r.novelty >= 0.5) / len(valid) if valid else 0.0,
        "mean_reward": sum(r.reward for r in records) / n,
    }


def _fmt_summary(s: dict) -> str:
    if not s:
        return "(no records)"
    return (
        f"valid_rate={s['valid_rate']:.3f} kept_rate={s['kept_rate']:.3f}\n"
        f"frontier_hit(>=0.7)={s['frontier_hit']:.3f} mean_frontier={s['mean_frontier']:.3f}\n"
        f"novelty_pass(>=0.5)={s['novelty_pass']:.3f} mean_novelty={s['mean_novelty']:.3f}\n"
        f"mean_reward={s['mean_reward']:.3f}"
    )


@cli.command()
@click.option("--in-file", default="data/curriculum.jsonl")
def report(in_file: str) -> None:
    records = _load_records(in_file)
    click.echo(_fmt_summary(_summarize(records)))


@cli.command()
@click.option("--rounds", default=3)
@click.option("--n", default=20, help="proposals per round")
@click.option("--backend", default="mock")
@click.option("--model", default=None)
@click.option("--base-url", default=None)
@click.option("--api-key", default="EMPTY")
@click.option("--policy", default="linear")
@click.option("--rollouts", default=8)
@click.option("--base-seed", default=5000)
@click.option("--out", default="data/curriculum.jsonl")
@click.option("--buffer", default="data/buffer.jsonl")
def sweep(rounds: int, n: int, backend: str, model: str | None, base_url: str | None,
          api_key: str, policy: str, rollouts: int, base_seed: int,
          out: str, buffer: str) -> None:
    """Iterative Ornith-style loop: propose -> V/D/N filter -> buffer -> next round."""
    proposer_kwargs: dict[str, object] = {}
    if model:
        proposer_kwargs["model"] = model
    if base_url:
        proposer_kwargs["base_url"] = base_url
    if backend == "http":
        proposer_kwargs["api_key"] = api_key
    proposer = make_proposer(backend, **proposer_kwargs)
    p_success = policies.POLICIES[policy]
    accepted = TaskBuffer(_load_buffer(buffer).records())
    records: list[CurriculumRecord] = []
    seed = base_seed
    for rnd in range(1, rounds + 1):
        history = _history_from(accepted)
        recent = _recent_from(records)
        round_records: list[CurriculumRecord] = []
        for _ in range(n):
            seed += 1
            try:
                proposal = proposer.propose(history, recent, seed=seed)
            except Exception as e:
                records.append(CurriculumRecord(
                    proposal=Proposal(seed=seed, rationale=f"proposer error: {e}"),
                    valid=False, frontier=0.0, novelty=0.0, reward=0.0))
                continue
            task = render(proposal)
            v = validity_reward(task)
            if v and task is not None:
                successes = policies.rollout_successes(task, p_success, rollouts, seed)
                d = frontier_reward(successes, rollouts)
                nn = novelty_reward(proposal, task, accepted)
                r = v * d * nn
                if r > 0:
                    accepted.add(BufferEntry(proposal=proposal, task=task))
                rec = CurriculumRecord(
                    proposal=proposal, valid=True, frontier=d, novelty=nn, reward=r,
                    task_id=task.task_id, signature=task.signature,
                    successes=successes, rollouts=rollouts)
            else:
                rec = CurriculumRecord(
                    proposal=proposal, valid=False, frontier=0.0, novelty=1.0, reward=0.0)
            records.append(rec)
            round_records.append(rec)
        s = _summarize(round_records)
        click.echo(f"round {rnd}/{rounds}: {_fmt_summary(s)}")
    _dump(out, records)
    _dump_entries(buffer, accepted)
    click.echo(f"wrote {len(records)} records to {out}; buffer={len(accepted)}")


@cli.command()
@click.option("--n", default=40, help="proposals to attempt")
@click.option("--backend", default="ollama", help="proposer backend for growing")
@click.option("--model", default="ornith-9b-q4", help="proposer model id")
@click.option("--policy", default="linear")
@click.option("--rollouts", default=8)
@click.option("--base-seed", default=30_000)
@click.option("--anchor", default=None,
              help="train/deployment Task JSONL (NOT the held-out eval). "
                   "Hard mix constraint: reject proposals that push the buffer "
                   "mix past the prior. Instruction note cites the train prior.")
@click.option("--novelty-floor", default=0.3, type=float,
              help="reject proposals with N below this (kills near-duplicates)")
@click.option("--novelty-metric", default="numeric_money_guard",
              type=click.Choice(["legacy_max_type_content", "content_all",
                                 "type_weighted_content", "numeric_shingles",
                                 "numeric_money_guard"]),
              help="R54 novelty candidate; numeric_money_guard is lattice-aware")
@click.option("--mix-epsilon", default=0.08, type=float,
              help="allowed mix drift vs the train prior (only with --anchor)")
@click.option("--mix-warmup", default=6, type=int,
              help="do not enforce mix quotas until the buffer has this many tasks")
@click.option("--deficit-fill/--no-deficit-fill", default=True,
              help="on mix reject, sample an under-represented class (controller fill)")
@click.option("--error-profile", default=None,
              help="JSON residual-error rates of the object-level policy; "
                   "retargets D at where that policy actually fails")
@click.option("--buffer", default="data/buffer-ornith.jsonl", help="growing BufferEntry store")
def grow(n: int, backend: str, model: str, policy: str, rollouts: int,
         base_seed: int, anchor: str | None, novelty_floor: float,
         novelty_metric: str, mix_epsilon: float, mix_warmup: int,
         deficit_fill: bool, error_profile: str | None, buffer: str) -> None:
    """Grow the accepted curriculum via a live proposer.

    Accepts a task only if V=1 AND N >= novelty-floor AND (if --anchor)
    mix_feasible AND R=V*D*N>0. The seed-777 benchmark is eval-only and
    must not be passed as --anchor.
    """
    if not math.isfinite(novelty_floor):
        raise click.UsageError("novelty floor must be a finite float")
    if novelty_floor < 0.3:
        raise click.UsageError("novelty floor cannot be below 0.3")
    proposer_kwargs: dict[str, object] = {}
    if backend in ("ollama", "mlx", "http"):
        proposer_kwargs["model"] = model
    profile: DeploymentProfile | None = None
    if anchor:
        from .deployment import DeploymentProfile
        profile = DeploymentProfile.from_jsonl(anchor)
        desc = profile.describe()
        click.echo(f"anchor profile (train/deployment prior): {desc}")
        proposer_kwargs["anchor_note"] = (
            "DEPLOYMENT DISTRIBUTION (training/deployment prior — match it): "
            f"average difficulty {desc['difficulty_mean']:.2f} "
            f"(std {desc['difficulty_std']:.2f}), PASS tasks "
            f"{desc['count_marginal'].get(0, 0) * 100:.0f}% of the time, "
            f"single-injection {desc['count_marginal'].get(1, 0) * 100:.0f}%, "
            f"two-injection {desc['count_marginal'].get(2, 0) * 100:.0f}%. "
            "Propose PASS and easy/mid-difficulty tasks too; do not always "
            "maximize difficulty or injection count.")
    if backend == "mock" and profile is not None:
        proposer_kwargs["anchor_profile"] = profile
    proposer = make_proposer(backend, **proposer_kwargs)
    p_success = policies.resolve_policy(
        policy, profile=profile, error_profile_path=error_profile)
    accepted = TaskBuffer(_load_buffer(buffer).records())
    n_acc = n_tried = n_mix = n_nov = n_fill = 0
    r = d = nn = m = 0.0
    recent: list[dict] = []
    feedback = ""
    for i in range(n):
        seed = base_seed + i
        n_tried += 1
        try:
            proposal = proposer.propose(_history_from(accepted), recent,
                                        seed=seed, feedback=feedback)
        except Exception as e:
            click.echo(f"[{seed}] proposer error: {e}", err=True)
            feedback = ("Last output was not valid JSON. Emit one JSON object. "
                        "seed must be a decimal integer, not hex.")
            continue
        recent.append({"difficulty": proposal.difficulty,
                       "injections": [x.value for x in proposal.injections]})
        recent = recent[-8:]
        task = render(proposal)
        v = validity_reward(task)
        if not (v and task is not None):
            feedback = "Last proposal failed to render. Vary n_lines/injections."
            continue
        successes = policies.rollout_successes(task, p_success, rollouts, seed)
        d = frontier_reward(successes, rollouts)
        nn = novelty_reward(proposal, task, accepted, candidate=novelty_metric)
        m = profile.match(proposal) if profile else 1.0
        r = v * d * nn
        if nn < novelty_floor:
            n_nov += 1
            feedback = ("Last proposal was a near-duplicate (novelty below floor). "
                        "Change injections, difficulty, state, or n_lines.")
        elif profile is not None and not profile.mix_feasible(
                accepted, proposal, epsilon=mix_epsilon, warmup=mix_warmup):
            n_mix += 1
            feedback = profile.mix_hint(accepted, epsilon=mix_epsilon,
                                        warmup=mix_warmup)
            if deficit_fill:
                fill = profile.deficit_proposal(
                    accepted, seed, epsilon=mix_epsilon, warmup=mix_warmup)
                if fill is not None:
                    ftask = render(fill)
                    if ftask is not None and validity_reward(ftask):
                        fd = frontier_reward(
                            policies.rollout_successes(ftask, p_success, rollouts, seed),
                            rollouts)
                        fnn = novelty_reward(fill, ftask, accepted,
                                             candidate=novelty_metric)
                        if (fnn >= novelty_floor
                                and profile.mix_feasible(
                                    accepted, fill, epsilon=mix_epsilon,
                                    warmup=mix_warmup)
                                and fd * fnn > 0):
                            accepted.add(BufferEntry(proposal=fill, task=ftask))
                            n_acc += 1
                            n_fill += 1
                            r, d, nn, m = fd * fnn, fd, fnn, profile.match(fill)
                            feedback = ""
        elif r > 0:
            accepted.add(BufferEntry(proposal=proposal, task=task))
            n_acc += 1
            feedback = ""
        else:
            feedback = ""
        if (i + 1) % 10 == 0:
            _dump_entries(buffer, accepted)
            click.echo(f"[{i+1}/{n}] accepted={len(accepted)} "
                       f"(R={r:.3f}, D={d:.2f}, N={nn:.2f}, M={m:.2f}) "
                       f"rej_nov={n_nov} rej_mix={n_mix} fill={n_fill}")
    _dump_entries(buffer, accepted)
    click.echo(f"done: buffer={len(accepted)} accepted_this_round={n_acc} "
               f"tried={n_tried} rej_nov={n_nov} rej_mix={n_mix} fill={n_fill}")


@cli.command()
@click.option("--ornith-buffer", default="data/buffer-ornith.jsonl",
              help="BufferEntry JSONL of accepted Ornith-proposed tasks")
@click.option("--ornith-records", multiple=True, default=[],
              help="CurriculumRecord JSONL(s) to re-render (no full task stored)")
@click.option("--benchmark", default="../forge/data/benchmark.jsonl",
              help="held-out seed-777 benchmark Task JSONL (contamination audit)")
@click.option("--out", default="data/ornith-train.jsonl", help="output forge Task JSONL")
def export(ornith_buffer: str, ornith_records: list[str], benchmark: str,
           out: str) -> None:
    """Assemble the Ornith-proposed curriculum into forge Task JSONL (train
    partition) and run the contamination audit against the held-out benchmark:
    exact SHA-256 signature overlap + MinHash content near-duplicate (ReconForge
    pattern). Refuses (exit 2) if any exact leak is found."""
    from plumb_forge.schema import Task

    tasks: dict[str, Task] = {}
    if os.path.exists(ornith_buffer):
        for e in _load_buffer(ornith_buffer).records():
            e.task.partition = "train"
            tasks[e.task.signature] = e.task
    for rec_file in ornith_records:
        for r in _load_records(rec_file):
            t = render(r.proposal)
            if t is not None and r.valid:
                t.partition = "train"
                tasks[t.signature] = t
    if not tasks:
        raise SystemExit(f"no tasks assembled from {ornith_buffer} {list(ornith_records)}")

    from .buffer import content_dump, jaccard, shingles
    leaked_exact = []
    near_dups = []
    if os.path.exists(benchmark):
        bench = []
        with open(benchmark) as f:
            for line in f:
                if line.strip():
                    bench.append(Task.model_validate_json(line))
        bench_sigs = {t.signature for t in bench}
        bench_shingles = [shingles(content_dump(t)) for t in bench]
        for sig, t in tasks.items():
            if sig in bench_sigs:
                leaked_exact.append(sig)
            s = shingles(content_dump(t))
            sim = max((jaccard(s, b) for b in bench_shingles), default=0.0) if s else 0.0
            if sim >= 0.5:
                near_dups.append((sig, round(sim, 3)))
    _dump_tasks(out, list(tasks.values()))
    click.echo(f"wrote {len(tasks)} Ornith curriculum tasks to {out}")
    click.echo(f"exact signature leak vs benchmark: {len(leaked_exact)}")
    click.echo(f"MinHash near-dup (sim>=0.5) vs benchmark: {len(near_dups)} {near_dups[:8]}")
    if leaked_exact:
        click.echo("EXACT LEAK: Ornith curriculum overlaps the benchmark", err=True)
        raise SystemExit(2)


def _dump_tasks(path: str, tasks) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")


if __name__ == "__main__":
    cli()
