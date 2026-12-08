"""Adversarial tests for eval/scripts/train_cells.sh, the parallel driver
behind `make trained-baseline-train`.

The defect under test: POSIX `wait` with no operands exits 0 once all
children have finished however they exited, so the previous recipe exited 0
even when every training cell crashed. The driver is exercised end to end
with a fake TORCH_PY that fails on demand; no torch, no training.
"""

import os
import stat
import subprocess
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent.parent
DRIVER = EVAL_DIR / "scripts" / "train_cells.sh"

FAKE_PY = """#!/bin/sh
# Fake torch interpreter: decides per-cell exit codes from FAIL_CELLS,
# a comma-separated list of "<arch>-<train>" cells that exit 1.
arch="" ; train=""
while [ $# -gt 0 ]; do
  case "$1" in
    --arch) arch=$2 ; shift 2 ;;
    --train) train=$2 ; shift 2 ;;
    *) shift ;;
  esac
done
echo "fake cell $arch-$train"
case ",$FAIL_CELLS," in
  *",$arch-$train,"*) exit 1 ;;
esac
exit 0
"""


@pytest.fixture()
def fake_py(tmp_path):
    p = tmp_path / "fake_torch_py"
    p.write_text(FAKE_PY)
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return p


def _run(fake_py, fail_cells: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, TORCH_PY=str(fake_py), FAIL_CELLS=fail_cells)
    return subprocess.run(["sh", str(DRIVER)], env=env, capture_output=True,
                          text=True, timeout=120)


def test_driver_exits_zero_when_all_cells_succeed(fake_py):
    r = _run(fake_py, "")
    assert r.returncode == 0, r.stderr
    for a in ("pos", "nopos"):
        for t in ("fixed", "random"):
            assert f"fake cell {a}-{t}" in r.stdout


def test_total_child_failure_exits_nonzero(fake_py):
    """The regression: all four cells crash. Bare `wait` exited 0 here."""
    r = _run(fake_py, "pos-fixed,pos-random,nopos-fixed,nopos-random")
    assert r.returncode != 0
    assert "failed" in r.stderr


def test_a_single_child_failure_exits_nonzero(fake_py):
    """Partial failure is failure: three good cells do not redeem one crash."""
    r = _run(fake_py, "nopos-random")
    assert r.returncode != 0
    assert "fake cell pos-fixed" in r.stdout  # the others still ran


def test_every_cell_combination_is_failing_capable(fake_py):
    """Adversarial sweep: each of the four cells, one at a time."""
    for cell in ("pos-fixed", "pos-random", "nopos-fixed", "nopos-random"):
        assert _run(fake_py, cell).returncode != 0, cell


def test_makefile_recipe_uses_the_driver():
    """The Makefile target must not regress to the bare-`wait` shape: the
    recipe invokes the driver and contains no unguarded `wait`."""
    text = (EVAL_DIR.parent / "Makefile").read_text()
    lines = text.splitlines()
    idx = next(i for i, ln in enumerate(lines)
               if ln.startswith("trained-baseline-train:"))
    recipe = []
    for ln in lines[idx + 1:]:
        if ln.startswith("\t"):
            recipe.append(ln)
        elif ln.strip():
            break
    body = "\n".join(recipe)
    assert "train_cells.sh" in body
    assert "wait" not in body
