from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def test_path_a_recheck_is_byte_identical():
    before = sha("docs/PATH_A_PAIRED.json")
    p = subprocess.run(["uv", "run", "python", "scripts/reproduce_path_a.py", "--check"],
                       cwd=ROOT / "curriculum", capture_output=True, text=True)
    assert p.returncode == 0, p.stderr + p.stdout
    assert sha("docs/PATH_A_PAIRED.json") == before


def test_documented_reproduce_command_is_in_readme_and_makefile():
    readme = (ROOT / "README.md").read_text()
    make = (ROOT / "Makefile").read_text()
    assert "make reproduce" in readme
    assert "reproduce: sync validate" in make
    assert "git diff --exit-code -- docs artifacts README.md" in make


def test_pinned_tool_and_runtime_versions():
    trained = (ROOT / "docs" / "TRAINED_BASELINE.json").read_text()
    lm = (ROOT / "docs" / "LM_ZERO_SHOT.json").read_text()
    model_pyproject = (ROOT / "model" / "pyproject.toml").read_text()
    eval_pyproject = (ROOT / "eval" / "pyproject.toml").read_text()
    assert "2.15.0+cpu" in trained
    assert "llama-cpp-python 0.3.38" in lm
    assert "torch==2.15.0+cpu" in model_pyproject
    assert "torch==2.15.0+cpu" in eval_pyproject
    assert "llama-cpp-python==0.3.38" in eval_pyproject
    assert "ruff==0.17.6" in eval_pyproject and "mypy==2.4.1" in eval_pyproject
    eval_lock = (ROOT / "eval" / "uv.lock").read_text()
    assert 'name = "llama-cpp-python"\nversion = "0.3.38"' in eval_lock
    assert 'name = "mypy"\nversion = "2.4.1"' in eval_lock
    assert 'name = "ruff"\nversion = "0.17.6"' in eval_lock
    assert 'name = "torch"\nversion = "2.15.0+cpu"' in eval_lock
    for package in ("forge", "model", "eval", "curriculum"):
        locked = subprocess.run(
            ["uv", "lock", "--check"], cwd=ROOT / package, capture_output=True, text=True
        )
        assert locked.returncode == 0, (package, locked.stderr, locked.stdout)


def test_ci_reproduce_lane_is_honestly_scoped_to_ubuntu():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "ubuntu-latest" in ci
    assert "macos-latest" not in ci
    assert "Linux font paths" in ci
    assert "make reproduce" in ci


def test_reproduce_covers_every_check_target():
    import re

    make = (ROOT / "Makefile").read_text()
    targets = {m.group(1) for m in re.finditer(r"^([A-Za-z0-9_-]+-check)\s*:", make, re.M)}
    m = re.search(r"^CHECKS\s*:=((?:[^\n]*\\\n)*[^\n]*)", make, re.M)
    assert m, "CHECKS variable missing"
    checks = set(m.group(1).replace(chr(92), " ").split())
    x = re.search(r"^EXTERNAL_CHECKS\s*:=(.*)$", make, re.M)
    assert x, "EXTERNAL_CHECKS variable missing"
    external = set(x.group(1).split())
    assert external == {"hub-check"}
    # v07-check is a future measurement-freshness gate.  Before the owner/AWS/tag
    # blockers clear it must fail closed, so it cannot be part of the always-green
    # prefreeze reproduce set; its refusal is pinned by test_v07.py instead.
    future_measurement_checks = {"v07-check"}
    assert targets <= checks | external | {"status-check"} | future_measurement_checks
    assert "status-check" not in checks  # reproduce adds it after CHECKS
    assert "v06-evidence-verify" in checks
    assert not external & checks


def test_readme_reproduce_scope_matches_check_inventory():
    readme = (ROOT / "README.md").read_text()
    assert "committed-artifact freshness checks in CHECKS" in readme
    assert "every artifact check" not in readme
    assert "hub-check" in readme and "v07-check" in readme
