"""The statistical helpers have one home, with frozen v0.6 exceptions visible."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCAN_ROOTS = [
    "forge/src",
    "forge/scripts",
    "model/src",
    "eval/plumb_eval",
    "eval/scripts",
    "curriculum/src",
    "curriculum/scripts",
]
def test_one_holm_definition():
    found = []
    for rel in SCAN_ROOTS:
        for path in (ROOT / rel).rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("holm"):
                    found.append((str(path.relative_to(ROOT)), node.name))
    unexpected = [x for x in found if x[0] != "forge/src/plumb_forge/stats.py"]
    assert unexpected == []
    assert ("forge/src/plumb_forge/stats.py", "holm") in found


def test_mypy_ignore_list_does_not_grow():
    caps = {"forge": 9, "model": 0, "eval": 7, "curriculum": 0}
    for package, cap in caps.items():
        data = tomllib.loads((ROOT / package / "pyproject.toml").read_text())
        overrides = data.get("tool", {}).get("mypy", {}).get("overrides", [])
        count = sum(len(o.get("module", [])) for o in overrides if o.get("ignore_errors"))
        assert count <= cap, (package, count, cap)
    forge_overrides = tomllib.loads((ROOT / "forge" / "pyproject.toml").read_text())["tool"]["mypy"]["overrides"]
    narrowed = sum(len(o.get("module", [])) for o in forge_overrides if o.get("disable_error_code") == ["var-annotated"])
    assert narrowed <= 5  # v0.6 split-glue modules only; not a growing ignore-errors list


def test_bootstrap_rng_and_percentile_implementations_stay_in_stats():
    needles = ("np.percentile", "np.nanpercentile", "np.random.default_rng", "rng.integers")
    offenders = []
    for rel in SCAN_ROOTS:
        for path in (ROOT / rel).rglob("*.py"):
            if str(path.relative_to(ROOT)) == "forge/src/plumb_forge/stats.py":
                continue
            text = path.read_text()
            for needle in needles:
                if needle in text:
                    offenders.append((str(path.relative_to(ROOT)), needle))
    assert offenders == []


def test_v06_split_glue_has_no_broad_ruff_exemption():
    data = tomllib.loads((ROOT / "forge" / "pyproject.toml").read_text())
    ignores = data["tool"]["ruff"]["lint"]["per-file-ignores"]
    assert "scripts/v06*.py" not in ignores
    assert "src/plumb_forge/v06_*.py" not in ignores
    assert "scripts/v06_pipeline.py" not in ignores
    assert "src/plumb_forge/v06_cli.py" not in ignores
    allowed = {
        "src/plumb_forge/v06_pipeline_audit.py": {"E702", "B007"},
        "src/plumb_forge/v06_pipeline_comparator.py": {"E702", "B007"},
        "src/plumb_forge/v06_pipeline_core.py": {"UP017"},
        "src/plumb_forge/v06_pipeline_generate.py": {"B007", "B905"},
        "src/plumb_forge/v06_pipeline_model.py": {"E702", "B007", "B905"},
    }
    for path, rules in allowed.items():
        assert set(ignores.get(path, [])) == rules
    assert "src/plumb_forge/v06_pipeline_frame.py" not in ignores
    assert "src/plumb_forge/v06_pipeline_verdict.py" not in ignores


def test_frozen_v06_permutation_exceptions_are_documented():
    stats_doc = (ROOT / "forge" / "src" / "plumb_forge" / "stats.py").read_text()
    assert "randomized_shuffle_p" in stats_doc
    assert "_permute_predictions_within_seed" in stats_doc
    assert "not new duplicated engineering" in stats_doc
