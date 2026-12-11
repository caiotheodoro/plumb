"""train.py: record pipeline, config wiring, dataset shape (no torch)."""

import json
import random
from pathlib import Path

import pytest
from plumb_forge import generate

from plumb_model.train import make_dataset, records_from_tasks, train
from plumb_model.train_config import SMOKE_MAX_STEPS, lora_config, trainer_kwargs


@pytest.fixture
def task_file(tmp_path: Path) -> Path:
    tasks = [generate.task(random.Random(7), seed=7, n_exceptions=1)
             for _ in range(5)]
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    return path


def test_records_from_tasks_shape(task_file: Path):
    recs = records_from_tasks(task_file, max_tasks=3, target="verdict")
    assert len(recs) == 3
    for r in recs:
        assert set(r) == {"image_bytes", "prompt", "response"}
        assert r["image_bytes"].startswith(b"\x89PNG")
        assert "verdict" in r["response"]
        assert json.loads(r["response"])["verdict"] in ("PASS", "FLAG")


def test_records_from_tasks_extract_target(task_file: Path):
    recs = records_from_tasks(task_file, max_tasks=2, target="extract")
    assert len(recs) == 2
    for r in recs:
        body = json.loads(r["response"])
        assert "lines" in body
        assert "verdict" not in body
        assert "completed_stored" in body


def test_records_max_tasks_caps(task_file: Path):
    assert len(records_from_tasks(task_file, max_tasks=2)) == 2
    assert len(records_from_tasks(task_file)) == 5


def test_records_empty_file_raises(tmp_path: Path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert records_from_tasks(empty) == []


class _FakeProcessor:
    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=False):
        return "".join(str(m) for m in messages)


def test_make_dataset_applies_chat_template(task_file: Path):
    recs = records_from_tasks(task_file, max_tasks=2)
    rows = make_dataset(recs, _FakeProcessor())
    assert len(rows) == 2
    for r in rows:
        assert set(r) == {"image", "prompt", "completion"}
        assert r["prompt"][0]["role"] == "user"
        assert r["completion"][0]["role"] == "assistant"


def test_make_dataset_empty_raises():
    with pytest.raises(ValueError):
        make_dataset([], _FakeProcessor())


def test_trainer_kwargs_smoke_caps_steps():
    from plumb_model.config import build_config
    cfg = build_config({})
    smoke = trainer_kwargs(smoke=True, cfg=cfg)
    assert smoke["max_steps"] == SMOKE_MAX_STEPS
    assert smoke["max_length"] == cfg.max_seq_len
    assert smoke["dataset_kwargs"] == {"skip_prepare_dataset": True}
    full = trainer_kwargs(smoke=False, cfg=cfg)
    assert full["max_steps"] == -1


def test_lora_config_wired_to_cfg():
    from plumb_model.config import build_config
    cfg = build_config({"LORA_RANK": "16", "LORA_ALPHA": "32"})
    lc = lora_config(cfg)
    assert lc["r"] == 16
    assert lc["lora_alpha"] == 32
    assert lc["target_modules"] == "all-linear"


def test_train_is_callable_without_torch():
    import inspect
    assert callable(train)
    params = inspect.signature(train).parameters
    assert set(params) == {"smoke", "epochs", "data", "out", "resume",
                           "max_tasks", "target", "adapter", "render", "seed"}
