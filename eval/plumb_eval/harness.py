"""Deterministic golden scoring harness (CONTRACTS.md §2, §6).

Loads forge Tasks (`plumb_forge.schema.Task`) plus a predictions JSONL (rows
`{task_id, verdict_json_or_null}`) or a predictor callable, scores each task
with `plumb_forge.score`, and renders the BENCHMARK.md metric table. Slow
predictors run under a ThreadPoolExecutor with JSONL checkpointing so runs
resume (CONTRACTS.md §6).
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

_FORGE_SRC = Path(__file__).resolve().parent.parent.parent / "forge" / "src"
if str(_FORGE_SRC) not in sys.path:
    sys.path.insert(0, str(_FORGE_SRC))

from plumb_forge.schema import (  # noqa: E402
    ExceptionType, HISTORICAL_EXCEPTION_TYPES,
    Exception_,
    Severity,
    Task,
    Verdict,
)
from plumb_forge.score import class_recall, score_predictions, summarize  # noqa: E402
from plumb_forge.verify import regold  # noqa: E402
from plumb_forge.version import BENCHMARK_VERSION, tasks_version  # noqa: E402,F401

Predictor = Callable[[Task], Verdict | dict | str | None]

_SEV_BY_TYPE = {
    ExceptionType.MATH_ERROR: Severity.HIGH,
    ExceptionType.OVERPAYMENT: Severity.HIGH,
    ExceptionType.CO_EXCEEDED: Severity.HIGH,
    ExceptionType.TOTAL_MISMATCH: Severity.HIGH,
    ExceptionType.RETAINAGE_ERROR: Severity.MEDIUM,
    ExceptionType.PRIOR_PAYMENT_ERROR: Severity.MEDIUM,
    ExceptionType.WAIVER_MISSING: Severity.MEDIUM,
    ExceptionType.DOUBLE_COUNT: Severity.MEDIUM,
    ExceptionType.PERCENT_OVERSTATED: Severity.LOW,
}


def load_tasks(path: str | Path, regold_stale: bool = True) -> list[Task]:
    """Load tasks. By default the stored gold is refreshed from the oracle
    (`plumb_forge.verify.regold`), so a benchmark v0.1 file - whose `:g`
    gold figures reject the true value - is scored against v0.2 gold. One
    warning reports how many stored verdicts were stale."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Task.model_validate_json(line))
    if regold_stale:
        mismatched: list[str] = []
        stale = regold(out, mismatched)
        if stale:
            warnings.warn(
                f"{path}: {stale}/{len(out)} stored gold verdicts were stale "
                "(pre-v0.2 `:g` figures); scoring against recomputed gold",
                stacklevel=2)
        if mismatched:
            # Hand-written gold (unit fixtures, external task files): the
            # oracle does not own these labels, so they are scored as stored.
            warnings.warn(
                f"{path}: {len(mismatched)}/{len(out)} tasks carry gold whose "
                "exception types differ from the oracle's; kept as stored",
                stacklevel=2)
    return out


def parse_verdict(raw) -> Verdict | None:
    if raw is None:
        return None
    if isinstance(raw, Verdict):
        return raw
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if isinstance(raw, dict):
        try:
            return Verdict.model_validate(raw)
        except Exception:
            return None
    return None


def load_predictions(path: str | Path) -> dict[str, Verdict | None]:
    out: dict[str, Verdict | None] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[row["task_id"]] = parse_verdict(row.get("verdict"))
    return out


@dataclass
class TaskScore:
    task_id: str
    core: dict  # score_predictions() output


def score_task(task: Task, predicted: Verdict | None) -> TaskScore:
    return TaskScore(task_id=task.task_id,
                     core=score_predictions(task.expected, predicted))


def aggregate(scores: list[TaskScore], expected: list[Verdict],
              predicted: list[Verdict | None]) -> dict[str, float]:
    n = len(scores)
    if not n:
        return {}
    core = summarize([s.core for s in scores])
    core["arithmetic_error_recall"] = class_recall(
        expected, predicted, ExceptionType.MATH_ERROR)
    return core


def run_predictor(tasks: list[Task], predict: Predictor, out: str | Path,
                  workers: int = 8, resume: bool = True) -> tuple[int, int]:
    out = Path(out)
    done = load_predictions(out) if resume and out.exists() else {}
    todo = [t for t in tasks if t.task_id not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with open(out, "a") as fh:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(predict, t): t for t in todo}
            for fut in as_completed(futures):
                t = futures[fut]
                try:
                    v = parse_verdict(fut.result())
                except Exception:
                    v = None
                row = json.dumps({"task_id": t.task_id,
                                  "verdict": None if v is None
                                  else v.model_dump(mode="json")})
                with lock:
                    fh.write(row + "\n")
                    fh.flush()
    return len(todo), len(done)


def mock_predictor(mode: str = "oracle", seed: int = 0, drop_rate: float = 0.0,
                   miss_rate: float = 0.0, phantom_rate: float = 0.0,
                   sleep: float = 0.0) -> Predictor:
    rng = random.Random(seed)

    if mode == "pass":
        def predict(task: Task) -> Verdict:
            return Verdict(verdict="PASS", exceptions=[])
        return predict

    def predict(task: Task) -> Verdict | None:
        if sleep:
            time.sleep(sleep)
        if mode == "oracle":
            return task.expected
        if rng.random() < drop_rate:
            return None
        kept = [e.model_copy() for e in task.expected.exceptions
                if rng.random() >= miss_rate]
        if phantom_rate and rng.random() < phantom_rate:
            present = {e.type for e in kept}
            free = [t for t in HISTORICAL_EXCEPTION_TYPES if t not in present]
            if free:
                t = rng.choice(free)
                kept.append(Exception_(
                    type=t, severity=_SEV_BY_TYPE[t], line="phantom",
                    observed="", corrected="", citation="", correction=""))
        return Verdict(verdict="FLAG" if kept else "PASS", exceptions=kept)
    return predict


def render_table(m: dict[str, float], model: str = "model",
                 as_row: bool = False,
                 version: str = BENCHMARK_VERSION) -> str:
    """`version` is the benchmark version of the scored tasks
    (`tasks_version(tasks)`); v0.2 and the position twin v0.3 are different
    benchmarks and their rows must not share a table unlabelled."""
    if as_row:
        return (f"| {model} | {m['severity_weighted_recall']:.3f} "
                f"| {m['high_recall']:.3f} | {m['precision']:.3f} "
                f"| {m['parse_rate']:.3f} |")
    rows = [
        ("Metric", "Value"),
        ("---", "---"),
        ("Severity-weighted recall", f"{m['severity_weighted_recall']:.4f}"),
        ("HIGH recall", f"{m['high_recall']:.4f}"),
        ("Precision", f"{m['precision']:.4f}"),
        ("Corrected-figure exact match", f"{m['corrected_figure_exact_match']:.4f}"),
        ("Arithmetic-error recall", f"{m['arithmetic_error_recall']:.4f}"),
        ("Parse rate", f"{m['parse_rate']:.4f}"),
        ("False positives / task", f"{m['false_positives_per_task']:.4f}"),
        ("n tasks (exception-bearing)",
         f"{int(m['n_tasks'])} ({int(m['n_exception_tasks'])})"),
        # Scored against gold recomputed by `load_tasks` (regold).
        ("Benchmark version (gold)", version),
    ]
    return "\n".join(f"| {a} | {b} |" for a, b in rows)
