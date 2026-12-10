"""Perfect-extraction ceiling control tests (issue #23, R39).

The ceiling is a pipeline correctness test, not a result: verdict accuracy
must be 1.0 by construction. Anything below 1.0 is a harness defect.
"""

import pytest
from plumb_forge.generate import benchmark_tasks

from plumb_eval.ceiling import CeilingInputError, ceiling_rows, verdict_accuracy

# The issue's control draw: v0.4 tasks (decimal retainage rounding), the
# benchmark draw sequence with position seed 303 and cue seed 404.
TASKS = benchmark_tasks(777, 300, 303, cue_seed=404)


def test_ceiling_is_one():
    rows = ceiling_rows(TASKS)
    assert len(rows) == 300
    assert verdict_accuracy(rows) == 1.0


def test_ceiling_is_one_on_float_versions():
    # v0.2 (float rounding) and its position twin v0.3: the control must
    # hold under both rounding rules, not only the decimal one.
    assert verdict_accuracy(ceiling_rows(benchmark_tasks(777, 100))) == 1.0
    assert verdict_accuracy(ceiling_rows(benchmark_tasks(777, 100, 303))) == 1.0


def test_ceiling_fails_closed_on_empty_input():
    with pytest.raises(CeilingInputError):
        ceiling_rows([])
    with pytest.raises(CeilingInputError):
        verdict_accuracy([])
