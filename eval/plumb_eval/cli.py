"""CLI: score predictions, run mock predictor, checkpoint-resume demo."""

from __future__ import annotations

import click

from plumb_forge.version import BenchmarkVersionError

from .harness import (
    HarnessInputError,
    aggregate,
    load_predictions,
    load_tasks,
    mock_predictor,
    BENCHMARK_VERSION,
    render_table,
    tasks_version,
    run_predictor,
    score_task,
    _unique_task_ids,
)


def _score(tasks_path: str, preds_path: str, model: str = "model",
           as_row: bool = False) -> str:
    tasks = load_tasks(tasks_path)
    v = tasks_version(tasks, tasks_path)
    task_ids = _unique_task_ids(tasks, tasks_path)
    preds = load_predictions(preds_path, v, task_ids)
    scores = [score_task(t, preds.get(t.task_id)) for t in tasks]
    m = aggregate(scores, [t.expected for t in tasks],
                  [preds.get(t.task_id) for t in tasks])
    if as_row and v != BENCHMARK_VERSION:
        model = f"{model} [benchmark v{v}]"
    return render_table(m, model=model, as_row=as_row, version=v)


@click.group()
def cli():
    pass


@cli.command()
@click.option("--tasks", required=True, type=click.Path(exists=True))
@click.option("--predictions", required=True, type=click.Path(exists=True))
@click.option("--row", is_flag=True, help="emit a single BENCHMARK.md row")
@click.option("--model", default="model")
def score(tasks: str, predictions: str, row: bool, model: str) -> None:
    try:
        click.echo(_score(tasks, predictions, model=model, as_row=row))
    except (HarnessInputError, BenchmarkVersionError) as e:
        # Input errors are operator-correctable facts about a file/line, not
        # Python tracebacks. Internal scorer defects still propagate normally.
        raise click.ClickException(str(e)) from e


@cli.command()
@click.option("--tasks", required=True, type=click.Path(exists=True))
@click.option("--out", default="results.jsonl")
@click.option("--mode", type=click.Choice(["oracle", "pass", "noisy"]),
              default="oracle")
@click.option("--workers", default=8)
@click.option("--seed", default=0)
@click.option("--drop-rate", default=0.0)
@click.option("--miss-rate", default=0.0)
@click.option("--phantom-rate", default=0.0)
@click.option("--no-resume", is_flag=True)
@click.option("--score", "show_score", is_flag=True)
def mock(tasks: str, out: str, mode: str, workers: int, seed: int,
         drop_rate: float, miss_rate: float, phantom_rate: float,
         no_resume: bool, show_score: bool) -> None:
    try:
        tasks_l = load_tasks(tasks)
        predict = mock_predictor(mode, seed, drop_rate, miss_rate, phantom_rate)
        n_ran, n_skipped = run_predictor(tasks_l, predict, out, workers,
                                         resume=not no_resume)
    except (HarnessInputError, BenchmarkVersionError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"scored {n_ran} new tasks, skipped {n_skipped} cached; "
               f"results in {out}")
    if show_score:
        try:
            click.echo("\n" + _score(tasks, out))
        except (HarnessInputError, BenchmarkVersionError) as e:
            raise click.ClickException(str(e)) from e


@cli.command()
@click.option("--tasks", required=True, type=click.Path(exists=True))
@click.option("--out", default="results.jsonl")
@click.option("--workers", default=4)
@click.option("--sleep", default=0.05)
def checkpoint_resume(tasks: str, out: str, workers: int, sleep: float) -> None:
    """Demo: run twice; the second pass must skip every completed id."""
    try:
        tasks_l = load_tasks(tasks)
    except HarnessInputError as e:
        raise click.ClickException(str(e)) from e
    predict = mock_predictor("oracle", sleep=sleep)
    try:
        n1, s1 = run_predictor(tasks_l, predict, out, workers)
        click.echo(f"pass 1: scored {n1}, skipped {s1}")
        n2, s2 = run_predictor(tasks_l, predict, out, workers)
    except (HarnessInputError, BenchmarkVersionError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"pass 2 (resume): scored {n2}, skipped {s2}")
    if n2 == 0 and s2 == len(tasks_l):
        click.echo("checkpoint/resume OK: pass 2 skipped all completed ids")
    else:
        raise SystemExit("checkpoint/resume failed: pass 2 re-scored ids")


if __name__ == "__main__":
    cli()
