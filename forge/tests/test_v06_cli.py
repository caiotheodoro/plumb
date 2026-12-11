"""v0.6 CLI packaging and frozen-tag boundary tests."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from plumb_forge.v06_cli import freeze

ROOT = Path(__file__).resolve().parents[2]
MAKEFILE = ROOT / "Makefile"
SCRIPT = ROOT / "forge" / "scripts" / "v06_pipeline.py"
MODULE_SUBCOMMANDS = {
    "freeze",
    "generate-audit",
    "validate",
    "leak",
    "comparator",
    "train-constant",
    "prepare-model",
    "frame-comparator",
    "terminal-verdict",
    "stability",
    "score-model",
    "dry-run",
}


def help_text(*argv: str) -> str:
    return subprocess.check_output([sys.executable, *argv, "--help"], cwd=ROOT / "forge", text=True)


def test_subcommands_match_makefile():
    make = MAKEFILE.read_text()
    used = set(re.findall(r"python -m plumb_forge\.v06_cli ([a-z-]+)", make))
    assert used
    assert used <= MODULE_SUBCOMMANDS
    assert {
        "freeze",
        "dry-run",
        "generate-audit",
        "validate",
        "leak",
        "comparator",
        "train-constant",
        "prepare-model",
        "frame-comparator",
        "terminal-verdict",
    } <= used


def test_frozen_tag_exists_and_matches_freeze_commit():
    kind = subprocess.check_output(["git", "cat-file", "-t", "v06-frozen-code"], cwd=ROOT, text=True).strip()
    peeled = subprocess.check_output(["git", "rev-parse", "v06-frozen-code^{commit}"], cwd=ROOT, text=True).strip()
    assert kind == "tag"
    assert peeled == "d1efee194de0905f3ec16c8186da355bec737ace"
    ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", "v06-frozen-code", "HEAD"], cwd=ROOT)
    assert ancestry.returncode == 0
    import json

    freeze_doc = json.loads((ROOT / "artifacts" / "v06" / "freeze.json").read_text())
    assert freeze_doc["code_commit"] == peeled


def test_frozen_and_refactored_cli_expose_same_subcommands():
    frozen = subprocess.check_output(
        ["git", "show", "v06-frozen-code:forge/scripts/v06_pipeline.py"], cwd=ROOT, text=True
    )
    frozen_names = set(re.findall(r'sub\.add_parser\("([^"]+)"', frozen))
    current = (ROOT / "forge" / "src" / "plumb_forge" / "v06_cli.py").read_text()
    current_names = set(re.findall(r'sub\.add_parser\("([^"]+)"', current))
    assert current_names == frozen_names == MODULE_SUBCOMMANDS


def test_shim_and_module_help_are_equivalent_after_program_name():
    module_help = help_text("-m", "plumb_forge.v06_cli")
    shim_help = help_text("scripts/v06_pipeline.py")
    assert shim_help.startswith("usage: v06_pipeline.py")
    assert module_help.startswith(("usage: python -m plumb_forge.v06_cli", "usage: v06_cli.py"))
    assert sorted(re.findall(r"\b(?:freeze|generate-audit|validate|leak|comparator|train-constant|prepare-model|frame-comparator|terminal-verdict|stability|score-model|dry-run)\b", module_help)) == sorted(
        re.findall(r"\b(?:freeze|generate-audit|validate|leak|comparator|train-constant|prepare-model|frame-comparator|terminal-verdict|stability|score-model|dry-run)\b", shim_help)
    )
    for name in MODULE_SUBCOMMANDS:
        assert name in module_help and name in shim_help


def test_split_preserves_frozen_function_source_bytes():
    import ast

    base = "33b6d55e6ac30f1e1e6e80d42e49de77da9af636"
    original = subprocess.check_output(["git", "show", f"{base}:forge/scripts/v06_pipeline.py"], cwd=ROOT, text=True)
    original_tree = ast.parse(original)
    original_funcs = {
        n.name: ast.get_source_segment(original, n)
        for n in original_tree.body
        if isinstance(n, ast.FunctionDef)
    }
    split_funcs = {}
    for path in sorted((ROOT / "forge" / "src" / "plumb_forge").glob("v06_pipeline_*.py")) + [
        ROOT / "forge" / "src" / "plumb_forge" / "v06_cli.py"
    ]:
        text = path.read_text()
        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                split_funcs[node.name] = ast.get_source_segment(text, node)
    assert set(split_funcs) == set(original_funcs)
    intentional = {"freeze"}  # only the close-out overwrite refusal is added
    assert {k for k in original_funcs if original_funcs[k] != split_funcs[k]} == intentional
    assert 'refusing to overwrite' in split_funcs["freeze"]


def installed_env() -> dict[str, str]:
    env = os.environ.copy()
    env["UV_NO_EDITABLE"] = "1"
    env.pop("PYTHONPATH", None)
    return env


def test_make_dry_run_executes_module_in_non_editable_installed_mode():
    probe = subprocess.check_output(
        [
            "uv",
            "run",
            "python",
            "-c",
            "import plumb_forge.v06_pipeline_core as m; print(m.__file__)",
        ],
        cwd=ROOT / "forge",
        env=installed_env(),
        text=True,
    ).strip()
    assert "/.venv/" in probe, probe
    result = subprocess.run(
        ["make", "v06-dry-run", "V06_DRY_N=1"],
        cwd=ROOT,
        env=installed_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout
    assert '"dry_run": "complete"' in result.stdout


def test_shim_dry_run_executes_in_non_editable_installed_mode(tmp_path):
    result = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/v06_pipeline.py",
            "dry-run",
            "--outdir",
            str(tmp_path),
            "--n",
            "1",
        ],
        cwd=ROOT / "forge",
        env=installed_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout
    assert '"dry_run": "complete"' in result.stdout
    assert (tmp_path / "oracle_validation.json").is_file()


def test_evidence_verifier_uses_frozen_tag_before_package_import():
    source = (ROOT / "forge" / "scripts" / "v06_evidence.py").read_text()
    archive_pos = source.index('["git", "archive", FROZEN_CODE_TAG')
    import_pos = source.index("from plumb_forge.v06_render import render_packet")
    assert 'FROZEN_CODE_TAG = "v06-frozen-code"' in source
    assert archive_pos < import_pos
    assert "sys.path.insert" in source[archive_pos:import_pos]
    assert "verify --no-log" in MAKEFILE.read_text()


def test_freeze_refuses_overwrite(tmp_path):
    out = tmp_path / "freeze.json"
    out.write_text("{}\n")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        freeze(out)
    assert out.read_text() == "{}\n"


def test_freeze_fingerprint_nonreconstructibility_caveat_is_in_governance():
    decisions = (ROOT / "docs" / "DECISIONS.md").read_text()
    assert "889c6d5b4e7e0e30bcdae5bce034322eaa3fe31a732889e1c05f4af8cad34bec" in decisions
    assert "9aba14fb1e4d085d99bca5325c20402b1830325e2d68f2dc682a4f0194b7aa21" in decisions
    assert "not claimed to reconstruct every byte" in decisions
