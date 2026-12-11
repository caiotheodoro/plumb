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
