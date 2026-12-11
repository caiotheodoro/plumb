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


def test_hf_train_message_dataset_masks_only_assistant_tokens(tmp_path):
    module = _load_script("hf_train_text.py")

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False,
                                return_dict=False, enable_thinking=False, **kwargs):
            ids = []
            for m in messages:
                if m["role"] == "assistant" and not add_generation_prompt:
                    ids.append(90)
                ids.append({"system": 1, "user": 2, "assistant": 4}[m["role"]])
                ids.append(len(m["content"]) % 50 + 10)
                if m["role"] == "assistant":
                    ids.append(5)
            if add_generation_prompt:
                ids.append(90)
            return ids

    row = {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT_TEXT},
        {"role": "user", "content": "form"},
        {"role": "assistant", "content": "{}"},
    ]}
    path = tmp_path / "train.jsonl"
    import json
    path.write_text(json.dumps(row) + "\n")
    ds = module.MessageDataset(path, FakeTokenizer(), 2048)
    item = ds[0]
    assert len(item["input_ids"]) == len(item["labels"])
    assistant_positions = [i for i, x in enumerate(item["labels"]) if x != -100]
    assert assistant_positions
    assert all(item["labels"][i] == item["input_ids"][i] for i in assistant_positions)
    assert item["labels"][:-3] == [-100] * (len(item["labels"]) - 3)


def test_hf_scripts_print_config_without_executing_or_writing(tmp_path):
    import subprocess
    import sys
    for script in ("hf_train_text.py", "hf_eval_text.py"):
        proc = subprocess.run(
            [sys.executable, str(CURRICULUM_ROOT / "scripts" / script), "--print-config"],
            text=True, capture_output=True, check=False, cwd=tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        assert CANONICAL_SYSTEM_PROMPT_SHA256 in proc.stdout
    assert list(tmp_path.iterdir()) == []
    assert not (CURRICULUM_ROOT / "adapters").exists()


def test_hf_recipe_surface_is_the_frozen_cuda_recipe():
    train = _load_script("hf_train_text.py")
    eval_module = _load_script("hf_eval_text.py")
    r = train.RECIPE
    assert r["lora_rank"] == 16 and r["lora_alpha"] == 32
    assert r["lora_dropout"] == 0.05 and r["lora_layers"] == "last 16"
    assert r["learning_rate"] == 1e-5 and r["epochs"] == 8
    assert r["max_sequence_length"] == 2048 and r["batch_size"] == 4
    assert eval_module.EVAL_RECIPE["decoding"] == "greedy"
    assert eval_module.EVAL_RECIPE["max_new_tokens"] == 300
    assert "layers_to_transform" in (CURRICULUM_ROOT / "scripts" / "hf_train_text.py").read_text()
    assert "do_sample=False" in (CURRICULUM_ROOT / "scripts" / "hf_eval_text.py").read_text()


def test_hf_eval_input_authentication_rejects_wrong_or_unauthenticated_files(tmp_path):
    import json
    module = _load_script("hf_eval_text.py")
    data = tmp_path / "data"
    data.mkdir()
    paths = []
    files = {}
    for i in range(5):
        path = data / f"eval-{i}.jsonl"
        path.write_text('{"task": 1}\n')
        paths.append(str(path))
        files[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": 1}
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps({"schema": "plumb.v07_seeds/1", "benchmark_version": "0.7", "files": files}))
    records = module.authenticate_eval_files(paths, str(seeds))
    assert len(records) == 5 and records[0]["sha256"] == files["eval-0.jsonl"]["sha256"]

    (data / "eval-0.jsonl").write_text('{"task": 1}\n{"task": 2}\n')
    with pytest.raises(ValueError, match="not the authenticated post-freeze"):
        module.authenticate_eval_files(paths, str(seeds))
    with pytest.raises(ValueError, match="canonical order"):
        module.authenticate_eval_files(list(reversed(paths)), str(seeds))
    with pytest.raises(ValueError, match="--seeds-file is required"):
        module.authenticate_eval_files(paths, None)
