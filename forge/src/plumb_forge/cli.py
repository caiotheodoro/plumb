"""CLI: pilot, split, leakprobe (same contract as sibling forge repos)."""

from __future__ import annotations

import os
import random

import click

from . import contamination
from .generate import benchmark_tasks, task
from .schema import Task


def _dump(tasks: list[Task], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")


def _load(path: str) -> list[Task]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(Task.model_validate_json(line))
    return out


@click.group()
def cli():
    pass


@cli.command()
@click.option("--seed", default=7)
@click.option("--n", default=400)
@click.option("--out", default="data/pilot.jsonl")
@click.option("--max-difficulty", default=1.0, help="upper bound for task difficulty 0..1")
def pilot(seed: int, n: int, out: str, max_difficulty: float) -> None:
    rng = random.Random(seed)
    tasks = [task(rng, seed, n_exceptions=rng.choice([0, 1, 1, 2]),
                  difficulty=round(rng.random() * max_difficulty, 2)) for _ in range(n)]
    _dump(tasks, out)
    n_flag = sum(1 for t in tasks if t.expected.verdict == "FLAG")
    click.echo(f"wrote {n} tasks to {out} ({n_flag} FLAG)")


@cli.command()
@click.option("--seed", default=777)
@click.option("--n", default=1000)
@click.option("--out", default="data/benchmark.jsonl")
@click.option("--train", default="data/train.jsonl")
@click.option("--allow-missing-train", is_flag=True,
              help="write the benchmark even though no train file was "
                   "checked; contamination is then reported as UNCHECKED")
@click.option("--position-seed", default=None, type=int,
              help="write the position twin (benchmark v0.3): same tasks, "
                   "line-level injections at positions drawn from this seed. "
                   "Omit for v0.2 (first/last line).")
@click.option("--cue-seed", default=None, type=int,
              help="with --position-seed, write the cue twin (benchmark "
                   "v0.4): every form carries applied change orders and a "
                   "waiver coverage that is not the amount due; gold "
                   "retainage is rounded half-up in decimal.")
@click.option("--cue-version", default="0.4",
              type=click.Choice(["0.4", "0.5", "0.7"]),
              help="with --cue-seed: 0.4 (default), 0.5, the narrow-band "
                   "cue twin (docs/DECISIONS.md R15), or 0.7, the v0.5 "
                   "bands with the corrected trade name.")
@click.option("--partition", default="benchmark")
def benchmark(seed: int, n: int, out: str, train: str,
              allow_missing_train: bool, position_seed: int | None,
              cue_seed: int | None, cue_version: str, partition: str) -> None:
    """Generate the held-out golden benchmark (seed 777), disjoint from
    train. The check runs BEFORE anything is written and refuses on any exact
    or near-duplicate overlap (CONTRACTS.md §4-§5). A missing train file is
    an error, not a silent pass."""
    from .version import tasks_version
    have_train = os.path.exists(train)
    if not have_train and not allow_missing_train:
        raise SystemExit(
            f"train file {train!r} not found: the contamination check cannot "
            "run. Pass --train, or --allow-missing-train to write an "
            "UNCHECKED benchmark. Nothing was written.")
    tasks = benchmark_tasks(seed, n, position_seed, partition, cue_seed,
                            cue_version)
    n_flag = sum(1 for t in tasks if t.expected.verdict == "FLAG")
    if have_train:
        rep = contamination.report(_load(train), tasks)
        status = (f"train_overlap={rep['exact_overlap']} "
                  f"near_duplicates={rep['near_duplicates']} "
                  f"template_overlap={rep['template_overlap']:.3f}")
        if rep["exact_overlap"] > 0 or rep["near_duplicates"] > 0:
            raise SystemExit(f"benchmark overlaps train ({status}); "
                             "nothing was written")
    else:
        status = "train_overlap=UNCHECKED (no train file)"
    _dump(tasks, out)
    click.echo(f"wrote {n} benchmark tasks (v{tasks_version(tasks)}) to {out} "
               f"({n_flag} FLAG) {status}")


@cli.command()
@click.option("--pilot", default="data/pilot.jsonl")
@click.option("--out-train", default="data/train.jsonl")
@click.option("--out-val", default="data/val.jsonl")
def split(pilot: str, out_train: str, out_val: str) -> None:
    tasks = _load(pilot)
    bins: dict[tuple, list[Task]] = {}
    for t in tasks:
        decile = min(9, int(t.difficulty * 10))  # real difficulty decile
        cls = "PASS" if t.expected.verdict == "PASS" else \
            ",".join(sorted({e.type.value for e in t.expected.exceptions}))
        bins.setdefault((decile, cls), []).append(t)
    train, val = [], []
    rng = random.Random(7)
    for group in bins.values():
        group = sorted(group, key=lambda t: t.task_id)
        rng.shuffle(group)
        n_val = max(1, round(len(group) * 0.2))
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    for t in train:
        t.partition = "train"
    for t in val:
        t.partition = "val"
    _dump(sorted(train, key=lambda t: t.task_id), out_train)
    _dump(sorted(val, key=lambda t: t.task_id), out_val)
    overlap = contamination.split_overlap(train, val)
    click.echo(f"train={len(train)} val={len(val)} overlap={overlap}")
    if overlap > 0:
        raise SystemExit("split overlap > 0")


@cli.command()
@click.option("--train", default="data/train.jsonl")
@click.option("--eval-file", default="data/val.jsonl")
def leakprobe(train: str, eval_file: str) -> None:
    """Monitor self-test: clean must read 0, and two PLANTED leaks must be
    caught - one-cent near-copies of eval tasks, and a verbatim eval task
    carrying a wrong stored signature. (The old check inserted hashes into
    the index and confirmed a dict lookup finds them; it could not fail.)"""
    train_tasks = _load(train)
    eval_tasks = _load(eval_file)
    clean = contamination.report(train_tasks, eval_tasks)
    k = min(10, len(eval_tasks))
    near = contamination.report(
        train_tasks + [contamination.plant_one_cent_copy(t)
                       for t in eval_tasks[:k]], eval_tasks)
    stale = contamination.report(
        train_tasks + [contamination.plant_stale_signature_copy(eval_tasks[0])],
        eval_tasks) if eval_tasks else {"exact_overlap": 0}
    click.echo(f"clean: exact={clean['exact_overlap']} "
               f"near={clean['near_duplicates']} / {clean['n_eval']}  "
               f"template_overlap={clean['template_overlap']:.3f}  "
               f"planted one-cent: near={near['near_duplicates']}/{k}  "
               f"planted stale-signature: exact={stale['exact_overlap']}/1")
    if (clean["exact_overlap"] != 0 or clean["near_duplicates"] != 0
            or near["near_duplicates"] < k or stale["exact_overlap"] < 1):
        raise SystemExit("contamination monitor failed its planted-leak check")


if __name__ == "__main__":
    cli()
