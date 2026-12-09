"""CUDA recipe skeletons reuse the canonical Path-A prompt byte-for-byte."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

from plumb_curriculum.textdata import SYSTEM_PROMPT_TEXT

CURRICULUM_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_SYSTEM_PROMPT_SHA256 = (
    "18573db51fa4e90529645aa928ef733c78402332357c3582904d1aecd18d7a5d"
)
PARAPHRASED_PROMPT = (
    "Return exactly one JSON array of exceptions, or [] for a clean form."
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _load_script(name: str):
    path = CURRICULUM_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canonical_system_prompt_hash_is_pinned():
    assert _sha256(SYSTEM_PROMPT_TEXT) == CANONICAL_SYSTEM_PROMPT_SHA256


@pytest.mark.parametrize(
    ("script", "recipe_name"),
    [
        ("hf_train_text.py", "RECIPE"),
        ("hf_eval_text.py", "EVAL_RECIPE"),
    ],
)
def test_cuda_recipes_use_canonical_system_prompt(script, recipe_name):
    module = _load_script(script)
    recipe = getattr(module, recipe_name)
    assert module.SYSTEM_PROMPT_TEXT == SYSTEM_PROMPT_TEXT
    assert recipe["system_prompt_sha256"] == CANONICAL_SYSTEM_PROMPT_SHA256


@pytest.mark.parametrize(
    "paraphrase",
    [
        PARAPHRASED_PROMPT,
        SYSTEM_PROMPT_TEXT + " ",
        SYSTEM_PROMPT_TEXT.replace("ONLY", "only", 1),
    ],
)
def test_paraphrased_system_prompt_hash_is_not_the_canonical_pin(paraphrase):
    assert _sha256(paraphrase) != CANONICAL_SYSTEM_PROMPT_SHA256
