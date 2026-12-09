"""train.py: record pipeline, config wiring, dataset shape (no torch)."""

import hashlib
import json
import random
import sys
import types
from pathlib import Path

import pytest

from plumb_forge import generate
from plumb_model.train import (
    make_dataset,
    records_from_tasks,
    resolve_base_revision,
    train,
    training_metadata,
)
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
                           "max_tasks", "target", "adapter", "render", "seed",
                           "base_revision"}


def test_resolve_base_revision_uses_immutable_hub_commit(monkeypatch):
    sha = "a" * 40
    fake_hub = types.SimpleNamespace(
        HfApi=lambda: types.SimpleNamespace(
            model_info=lambda model_id: types.SimpleNamespace(sha=sha.upper())
        )
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    assert resolve_base_revision("org/model") == sha


def test_resolve_base_revision_rejects_mutable_names():
    with pytest.raises(ValueError, match="immutable"):
        resolve_base_revision("org/model", "main")
    with pytest.raises(ValueError, match="immutable"):
        resolve_base_revision("org/model", "abc123")


def test_resolve_base_revision_fails_closed_without_hub_sha(monkeypatch):
    fake_hub = types.SimpleNamespace(
        HfApi=lambda: types.SimpleNamespace(
            model_info=lambda model_id: types.SimpleNamespace(sha=None)
        )
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    with pytest.raises(RuntimeError, match="no commit sha"):
        resolve_base_revision("org/model")


def test_training_metadata_writes_real_pin_and_data_hash(tmp_path: Path):
    data = tmp_path / "train.jsonl"
    payload = b'{"synthetic": true}\n'
    data.write_bytes(payload)
    sha = "b" * 40
    meta = training_metadata(
        seed=2,
        tasks_file=data,
        base_model="org/model",
        base_revision=sha,
        render="official",
        epochs=3,
    )
    assert meta == {
        "seed": 2,
        "data_seed": 2,
        "data_sha256": hashlib.sha256(payload).hexdigest(),
        "base_model": "org/model",
        "base_revision": sha,
        "render": "official",
        "epochs": 3,
    }
    assert meta["base_revision"] is not None


def test_training_metadata_fails_closed_on_mutable_revision(tmp_path: Path):
    data = tmp_path / "train.jsonl"
    data.write_text("{}\n")
    with pytest.raises(ValueError, match="commit-SHA"):
        training_metadata(
            seed=2,
            tasks_file=data,
            base_model="org/model",
            base_revision="main",
            render="official",
            epochs=3,
        )


def test_seeded_train_passes_revision_and_writes_metadata(monkeypatch, task_file: Path, tmp_path: Path):
    """Metadata integration with heavy ML modules faked, not a training run."""
    revision = "c" * 40
    seen = {"processor": {}, "model": {}}

    class FakeDataset(list):
        column_names = ["image", "prompt", "completion"]

        @classmethod
        def from_list(cls, rows):
            return cls(rows)

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            seen["processor"] = {"model_id": model_id, **kwargs}
            return cls()

    class FakeModel:
        def __init__(self):
            self.config = types.SimpleNamespace(use_cache=True)

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            seen["model"] = {"model_id": model_id, **kwargs}
            return FakeModel()

    class FakeLoraConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeTrainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def train(self, resume_from_checkpoint=None):
            assert resume_from_checkpoint is None

        def save_model(self, final):
            Path(final).mkdir(parents=True, exist_ok=True)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(
        Dataset=FakeDataset,
        concatenate_datasets=lambda datasets: datasets[0],
    ))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoModelForImageTextToText=FakeAutoModel,
        AutoProcessor=FakeProcessor,
    ))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(
        LoraConfig=FakeLoraConfig,
        get_peft_model=lambda model, cfg: model,
        PeftModel=types.SimpleNamespace(),
    ))
    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(
        SFTTrainer=FakeTrainer,
        SFTConfig=FakeSFTConfig,
    ))

    out = tmp_path / "adapter"
    result = train(
        smoke=False,
        epochs=2,
        data=str(task_file),
        out=str(out),
        max_tasks=2,
        target="extract",
        render="official",
        seed=2,
        base_revision=revision,
    )

    assert result == f"{out}/final"
    assert seen["processor"]["revision"] == revision
    assert seen["model"]["revision"] == revision
    meta = json.loads((out / "plumb_train.json").read_text())
    assert meta["seed"] == 2
    assert meta["data_seed"] == 2
    assert meta["data_sha256"] == hashlib.sha256(task_file.read_bytes()).hexdigest()
    assert meta["base_model"]
    assert meta["base_revision"] == revision
    assert meta["render"] == "official"
    assert meta["epochs"] == 2
