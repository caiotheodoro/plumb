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
    proposer_kwargs = {}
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
    proposer_kwargs = {}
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


if __name__ == "__main__":
    cli()