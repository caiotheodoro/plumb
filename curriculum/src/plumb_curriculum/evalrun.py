"""Model-free I/O for the Path-A eval (`scripts/mlx_eval_text.py`).

Kept out of the script so it is testable without MLX: loading eval records,
loading an artifact to resume, and assembling the artifact. All three enforce
one rule - a scored row is only meaningful next to the gold version it was
scored against - so records, rows and the artifact carry `benchmark_version`
and a mismatch (or a missing stamp) is an error, not a warning.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from plumb_forge.score import summarize
from plumb_forge.version import (
    BENCHMARK_VERSION,
    VERSION_KEY,
    BenchmarkVersionError,
    require_current,
    stamp,
)


def load_eval_records(path: str | Path, limit: int = 0) -> list[dict]:
    """Eval records written by `textdata.build_eval_records`. Raises
    `BenchmarkVersionError` if any record lacks the current version stamp
    (e.g. a records file built before v0.2, whose `expected_forge` is the
    stale `:g` gold)."""
    with open(path) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    require_current(recs, str(path))
    return recs[:limit] if limit else recs


def load_resume(artifact_path: str | Path) -> dict | None:
    """The existing artifact to resume from, or None if there is none.
    Refuses an artifact scored under another benchmark version or carrying
    unstamped rows: resuming it would mix gold versions in one summary."""
    p = Path(artifact_path)
    if not p.exists():
        return None
    old = json.loads(p.read_text())
    if old.get(VERSION_KEY) != BENCHMARK_VERSION:
        raise BenchmarkVersionError(
            f"{p}: artifact is benchmark "
            f"{'v' + str(old[VERSION_KEY]) if old.get(VERSION_KEY) else 'unstamped'}, "
            f"current is v{BENCHMARK_VERSION}; refusing to resume. Use a new "
            "--run name or --out-dir.")
    require_current(old.get("per_prediction", []), f"{p} per_prediction")
    require_current(old.get("results_accum", []), f"{p} results_accum")
    return old


def scored_row(score: dict) -> dict:
    """A `score_predictions` row stamped with the benchmark version."""
    return stamp(dict(score))


def prediction_row(rec: dict, score: dict, n_pred: int, n_exp: int) -> dict:
    return stamp({
        "task_id": rec["task_id"], "difficulty": rec["difficulty"],
        "parsed": score["parsed"] == 1.0, "n_pred": n_pred, "n_exp": n_exp,
    })


def build_artifact(run: str, base_model: str, adapter: str | None,
                   results: list[dict], outputs: list[dict],
                   old: dict | None = None) -> dict:
    """Assemble the eval artifact; `old` is a `load_resume` result."""
    all_results = (old.get("results_accum", []) if old else []) + results
    all_outputs = (old.get("per_prediction", []) if old else []) + outputs
    require_current(all_results, "results_accum")
    require_current(all_outputs, "per_prediction")
    return {
        "run": run, "base_model": base_model, "adapter": adapter,
        VERSION_KEY: BENCHMARK_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n": len(all_outputs), "metrics": summarize(all_results),
        "per_prediction": all_outputs, "results_accum": all_results,
    }
