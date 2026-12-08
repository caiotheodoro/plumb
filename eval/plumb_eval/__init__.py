"""Plumb deterministic golden eval harness (workstream D)."""

from .harness import (
    HarnessPredictionError,
    aggregate,
    load_predictions,
    load_tasks,
    mock_predictor,
    parse_verdict,
    render_table,
    run_predictor,
    score_task,
)

__all__ = [
    "HarnessPredictionError",
    "aggregate",
    "load_predictions",
    "load_tasks",
    "mock_predictor",
    "parse_verdict",
    "render_table",
    "run_predictor",
    "score_task",
]
