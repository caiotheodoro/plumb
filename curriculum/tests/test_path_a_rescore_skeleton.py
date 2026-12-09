"""Offline fixture tests for the future adapter re-score command."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "path_a_rescore", ROOT / "curriculum" / "scripts" / "path_a_rescore.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_fixture_manifest_and_rows_match():
    out = mod.check_fixture(ROOT / "fixtures" / "path_a_rescore")
    assert out["status"] == "fixture_match"
    assert out["adapters"] == 1
    assert out["mismatches"] == []
    assert out["measurement"] is False


def test_real_mode_refuses_without_verified_adapter_pins(capsys):
    assert mod.main([]) == 2
    assert "blocked" in capsys.readouterr().err
