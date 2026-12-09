"""Config: .env parsing, defaults vs .env.example, typed coercion."""

from pathlib import Path

from plumb_model.config import (
    DEFAULTS,
    Config,
    build_config,
    get_config,
    load_env,
    reset_config,
)


def test_load_env_parses_lines(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n"
        "BASE_MODEL=Qwen/x\n"
        "export HF_TOKEN=\"tok-123\"\n"
        "MAX_SEQ_LEN= 2048 \n"
        "GARBAGE\n"
    )
    parsed = load_env(env)
    assert parsed["BASE_MODEL"] == "Qwen/x"
    assert parsed["HF_TOKEN"] == "tok-123"
    assert parsed["MAX_SEQ_LEN"] == "2048"
    assert "GARBAGE" not in parsed


def test_build_config_defaults_match_env_example():
    cfg = build_config({})
    assert cfg.base_model == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert cfg.base_model_fallback == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert cfg.frontier_models == ["Qwen/Qwen3.8-2.4T-A95B", "deepseek-v4-flash"]
    assert cfg.hf_token == ""
    assert cfg.lora_rank == 32
    assert cfg.lora_alpha == 64
    assert cfg.lora_dropout == 0.05
    assert cfg.qlora_bits == 4
    assert cfg.max_seq_len == 4096
    assert cfg.grpo_g == 8
    assert cfg.seed_train == 7
    assert cfg.seed_bench == 777
    assert cfg.modal_profile == "your-modal-profile"
    assert cfg.gcp_project == "your-gcp-project"


def test_build_config_overrides():
    cfg = build_config({"LORA_RANK": "16", "QLORA_BITS": "8", "SEED_TRAIN": "99"})
    assert cfg.lora_rank == 16
    assert cfg.qlora_bits == 8
    assert cfg.seed_train == 99


def test_coercion_falls_back_on_garbage():
    cfg = build_config({"LORA_RANK": "abc", "LORA_DROPOUT": "x"})
    assert cfg.lora_rank == 32
    assert cfg.lora_dropout == 0.05


def test_get_config_returns_cached_config(monkeypatch):
    reset_config()
    monkeypatch.setenv("BASE_MODEL", "Qwen/env-override")
    cfg = get_config()
    assert cfg.base_model == "Qwen/env-override"
    assert get_config() is cfg
    reset_config()


def test_config_is_dataclass_with_raw_view():
    cfg = build_config({"GRPO_G": "16"})
    assert isinstance(cfg, Config)
    assert cfg.grpo_g == 16
    assert cfg.raw["GRPO_G"] == "16"
    assert "BASE_MODEL" in DEFAULTS
