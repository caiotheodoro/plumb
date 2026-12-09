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
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

_FORGE_SRC = Path(__file__).resolve().parent.parent.parent / "forge" / "src"
if str(_FORGE_SRC) not in sys.path:
    sys.path.insert(0, str(_FORGE_SRC))

from plumb_forge.schema import (  # noqa: E402
    HISTORICAL_EXCEPTION_TYPES,
    Exception_,
    ExceptionType,
    Severity,
    Task,
    Verdict,
)
from plumb_forge.score import class_recall, score_predictions, summarize  # noqa: E402
from plumb_forge.verify import regold  # noqa: E402
from plumb_forge.version import (  # noqa: E402,F401
    BENCHMARK_VERSION,
    require_current,
    stamp,
    tasks_version,
)


class HarnessInputError(ValueError):
    """Malformed harness input, with file/line context instead of a traceback.

    `line` is the 1-based JSONL line number when the defect is row-local.
    The exception carries structured attributes so callers and tests do not
    have to parse the message.
    """

    def __init__(self, path: str | Path, problem: str, line: int | None = None):
        self.path = str(path)
        self.line = line
        self.problem = problem
        where = f"{self.path}:{line}" if line is not None else self.path
        super().__init__(f"{where}: {problem}")


def _read_jsonl_objects(path: str | Path) -> list[tuple[dict, int]]:
    rows: list[tuple[dict, int]] = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise HarnessInputError(
                    path, f"malformed JSON ({e.msg})", lineno) from e
            if not isinstance(row, dict):
                raise HarnessInputError(
                    path, f"JSONL row is {type(row).__name__}, not an object",
                    lineno)
            rows.append((row, lineno))
    return rows


def _unique_task_ids(tasks: list[Task], source: str = "tasks") -> set[str]:
    seen: set[str] = set()
    for t in tasks:
        if t.task_id in seen:
            raise HarnessInputError(
                source, f"duplicate task_id {t.task_id!r} in task input")
        seen.add(t.task_id)
    return seen


def _prediction_rows(path: str | Path, expected_ids: set[str] | None = None
                     ) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    for row, lineno in _read_jsonl_objects(path):
        tid = row.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise HarnessInputError(
                path, "prediction row has no non-empty string task_id", lineno)
        if tid in seen:
            raise HarnessInputError(
                path, f"duplicate prediction task_id {tid!r}; refusing to "
                      "choose one row silently", lineno)
        if expected_ids is not None and tid not in expected_ids:
            raise HarnessInputError(
                path, f"unknown prediction task_id {tid!r} for this task file",
                lineno)
        seen.add(tid)
        rows.append(row)
    return rows


class HarnessPredictionError(RuntimeError):
    """A predictor raised inside a worker instead of returning a verdict.

    This is a harness/child failure, not model output: degrading it to a
    null verdict would write a parse-miss row the model never produced and
    the run would silently score a crashed evaluation as model behavior.
    The original exception is chained (`__cause__`) and every failed task id
    is named in `failures`.
    """

    def __init__(self, failures: list[tuple[str, BaseException]]):
        self.failures = list(failures)
        detail = "; ".join(
            f"{tid}: {type(e).__name__}: {e}" for tid, e in self.failures[:5])
        super().__init__(
            f"predictor raised on {len(self.failures)} task(s) ({detail}). "
            "No rows were written for these tasks; fix the predictor and "
            "resume the run.")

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
    warning reports how many stored verdicts were stale.

    Malformed JSON and schema-invalid rows raise `HarnessInputError` with
    file/line context. Duplicate task ids are rejected by the scoring/run
    seam (`_unique_task_ids`), after benchmark-version validation."""
    out = []
    for row, lineno in _read_jsonl_objects(path):
        try:
            out.append(Task.model_validate(row))
        except ValidationError as e:
            raise HarnessInputError(
                path, f"invalid task row ({e})", lineno) from e
    # Duplicate ids are rejected at the scoring/run seam rather than here:
    # benchmark twins intentionally reuse task ids across versions, and the
    # mixed-version error is more specific when a file concatenates them.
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


def load_predictions(path: str | Path, version: str,
                     expected_ids: set[str] | None = None
                     ) -> dict[str, Verdict | None]:
    """Rows of a predictions JSONL keyed by task_id. `version` is the
    benchmark version of the tasks the rows are scored against
    (`tasks_version(tasks)`): scoring is a scoring path under CONTRACTS §6,
    so every row must carry `benchmark_version == version` — unstamped rows
    and rows stamped with another version raise `BenchmarkVersionError`,
    exactly as resume validation does. Without this a v0.3 results file
    scored against v0.2 gold (or the reverse) is a silently wrong table.

    Malformed JSON, missing/duplicate ids and — when `expected_ids` is given
    — ids absent from the task file raise `HarnessInputError`. Scoring may
    tolerate missing predictions (they are misses) but never ambiguous or
    foreign rows."""
    rows = _prediction_rows(path, expected_ids)
    require_current(rows, str(path), version)
    return {row["task_id"]: parse_verdict(row.get("verdict")) for row in rows}


@dataclass
class TaskScore:
    task_id: str
    core: dict  # score_predictions() output


def score_task(task: Task, predicted: Verdict | None) -> TaskScore:
    return TaskScore(task_id=task.task_id,
                     core=score_predictions(task.expected, predicted))


def aggregate(scores: list[TaskScore], expected: list[Verdict],
              predicted: list[Verdict | None]) -> dict[str, float | None]:
    n = len(scores)
    if not n:
        return {}
    core = summarize([s.core for s in scores])
    core["arithmetic_error_recall"] = class_recall(
        expected, predicted, ExceptionType.MATH_ERROR)
    return core


def run_predictor(tasks: list[Task], predict: Predictor, out: str | Path,
                  workers: int = 8, resume: bool = True) -> tuple[int, int]:
    """Run `predict` over `tasks`, checkpointing one row per task.

    CONTRACTS §6: every written row carries `benchmark_version` of the task
    file (a mixed-version task file is refused by `tasks_version`), and
    resuming a results file whose rows carry another version - or none - is
    an error, never a silent mix of gold versions.

    `resume=True` refuses a cache with malformed rows, duplicates, unknown
    ids, or a wrong benchmark-version stamp. `resume=False` is explicit
    overwrite semantics and truncates any existing output before writing.

    A predictor that returns an out-of-vocabulary or malformed verdict is a
    parse miss (row with null verdict). A predictor that *raises* is a
    child evaluation failure: no row is written for the task and a
    `HarnessPredictionError` propagates the exact failure after the
    remaining workers finish, so a crashed run cannot masquerade as model
    behavior. Rows already checkpointed stay valid for resume.
    """
    out = Path(out)
    version = tasks_version(tasks, "tasks")
    task_ids = _unique_task_ids(tasks, "tasks")
    done: dict[str, Verdict | None] = {}
    if resume and out.exists():
        raw_rows = _prediction_rows(out, task_ids)
        require_current(raw_rows, str(out), version)
        done = {row["task_id"]: parse_verdict(row.get("verdict"))
                for row in raw_rows}
    todo = [t for t in tasks if t.task_id not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failures: list[tuple[str, BaseException]] = []
    # resume=False is overwrite semantics: opening in append mode used to
    # duplicate every row while reporting the tasks as freshly run. Resume
    # validation above is the refuse path for a wrong or ambiguous cache.
    with open(out, "a" if resume else "w") as fh:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(predict, t): t for t in todo}
            for fut in as_completed(futures):
                t = futures[fut]
                try:
                    v = parse_verdict(fut.result())
                except Exception as e:
                    failures.append((t.task_id, e))
                    continue
                row = json.dumps(stamp({"task_id": t.task_id,
                                        "verdict": None if v is None
                                        else v.model_dump(mode="json")},
                                       version))
                with lock:
                    fh.write(row + "\n")
                    fh.flush()
    if failures:
        raise HarnessPredictionError(failures) from failures[0][1]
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


def render_table(m: dict[str, float | None], model: str = "model",
                 as_row: bool = False,
                 version: str = BENCHMARK_VERSION) -> str:
    """`version` is the benchmark version of the scored tasks
    (`tasks_version(tasks)`); v0.2 and the position twin v0.3 are different
    benchmarks and their rows must not share a table unlabelled."""
    def fmt(value, digits: int) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    if as_row:
        return (f"| {model} | {m['severity_weighted_recall']:.3f} "
                f"| {m['high_recall']:.3f} | {fmt(m['precision'], 3)} "
                f"| {m['parse_rate']:.3f} |")
    rows = [
        ("Metric", "Value"),
        ("---", "---"),
        ("Severity-weighted recall", f"{m['severity_weighted_recall']:.4f}"),
        ("HIGH recall", f"{m['high_recall']:.4f}"),
        ("Precision", fmt(m['precision'], 4)),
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
