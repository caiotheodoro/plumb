"""Operational-documentation consistency gates.

These tests pin the cloud/training/interface wording that previously drifted
away from the repository rules. They are documentation tests only: they do not
run cloud jobs, training, or model inference.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _read(path: str) -> str:
    return (ROOT / path).read_text()


def _env_example() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in _read(".env.example").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _config_defaults() -> dict[str, str]:
    tree = ast.parse((ROOT / "model/src/plumb_model/config.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "DEFAULTS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
        if (isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "DEFAULTS"):
            return ast.literal_eval(node.value)
    raise AssertionError("DEFAULTS not found in plumb_model.config")


def test_env_example_is_exactly_the_config_interface():
    example = _env_example()
    defaults = _config_defaults()
    assert set(example) == set(defaults)
    for key in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "QWEN_BASE_URL",
        "QWEN_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_API_KEY",
        "MODEL_BASE_URL",
        "MODEL_API_KEY",
        "HF_TOKEN",
    ):
        assert example[key] == "", key


def test_cloud_readme_matches_current_compute_rules():
    text = _read("cloud/README.md")
    low = text.lower()
    assert "training runs on aws only" in low
    assert "modal is a backup only" in low
    assert "gcp is not a live fallback" in low
    assert "27b/28b" in low
    assert "untested at this commit" in low
    assert "do not train on the laptop" in low
    for stale in (
        "Modal (primary)",
        "GCP (fallback)",
        "PASSED 2026-08-19",
        "SMOKE OK",
        "must pass before any real training",
        "free credits",
    ):
        assert stale not in text


def test_eval_readme_pins_prediction_schema_and_scorer_truth():
    text = _read("eval/README.md")
    assert '"benchmark_version"' in text
    assert '"task_id"' in text
    assert 'payload key is literally `verdict`' in text
    assert "Current scorer semantics" in text
    assert "scorer 3" in text
    assert "zero-emission precision" in text
    assert "Known zero-denominator limitation" in text
    assert "right type on the wrong line" in text
    assert "generate data before `make eval`" in text
    assert "not benchmark evidence" in text


def test_curriculum_readme_quarantines_live_and_machine_local_operations():
    text = _read("curriculum/README.md")
    assert "untested at this commit" in text
    assert "Training is AWS-only" in text
    assert "make path-a-check" in text
    assert "never the held-out benchmark" in text
    for stale in (
        "/var/folders",
        "~/.ssh",
        "16GB Mac",
        "on the M5",
        "run in the background",
        "quota-blocked today",
        "plumb-diag2.pem",
        "Modal (bf16, best quality",
    ):
        assert stale not in text


def test_handoff_banner_does_not_present_history_as_current_operations():
    first_line = _read("docs/HANDOFF.md").splitlines()[0].lower()
    assert "historical" in first_line
    assert "cloud/readme.md" in first_line
    assert "nothing below is a current cloud-operability" in first_line
    assert "aws operating notes below are current" not in first_line


def test_operational_docs_have_no_machine_specific_or_secret_operational_details():
    texts = [
        _read("cloud/README.md"),
        _read("curriculum/README.md"),
        _read("eval/README.md"),
        _read("docs/methodology.md"),
        _read(".env.example"),
    ]
    joined = "\n".join(texts)
    for forbidden in (
        "/var/folders",
        "/Users/",
        "/home/ubuntu/sft",
        "plumb-diag2.pem",
        "you@" + "example.com",
        "api.openai.com/v1",
        "api.deepseek.com/v1",
    ):
        assert forbidden not in joined


def test_methodology_copied_cloud_placeholders_are_removed():
    text = _read("docs/methodology.md")
    assert "your-gcp-project" not in text
    assert "you@" + "example.com" not in text
    assert "GCP is not a live fallback" in text
