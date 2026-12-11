"""Train config: smoke SFT kwargs, LoRA/RLVR config, dummy records."""

from plumb_model.config import build_config
from plumb_model.schema import SYSTEM_PROMPT, parse
from plumb_model.train_config import (
    SMOKE_MAX_STEPS,
    USER_PROMPT,
    dummy_sft_records,
    lora_config,
    rlvr_config,
    trainer_kwargs,
)


def test_smoke_trainer_kwargs_4bit_and_capped_steps():
    kwargs = trainer_kwargs(smoke=True)
    assert kwargs["max_steps"] == SMOKE_MAX_STEPS == 4
    assert kwargs["num_train_epochs"] == 1
    assert kwargs["per_device_train_batch_size"] == 1
    assert kwargs["gradient_accumulation_steps"] == 4
    assert kwargs["gradient_checkpointing"] is True
    assert kwargs["bf16"] is True
    assert kwargs["output_dir"] == "/checkpoints/sft"


def test_full_trainer_kwargs_use_env_max_seq_len():
    cfg = build_config({"MAX_SEQ_LEN": "8192", "QLORA_BITS": "8"})
    kwargs = trainer_kwargs(smoke=False, cfg=cfg)
    assert kwargs["max_steps"] == -1
    assert kwargs["max_length"] == 8192


def test_lora_config_from_env():
    cfg = build_config({"LORA_RANK": "16", "LORA_ALPHA": "32", "LORA_DROPOUT": "0.1"})
    lora = lora_config(cfg)
    assert lora["r"] == 16
    assert lora["lora_alpha"] == 32
    assert lora["lora_dropout"] == 0.1
    assert lora["target_modules"] == "all-linear"
    assert lora["task_type"] == "CAUSAL_LM"


def test_rlvr_config_dataclass():
    cfg = build_config({"GRPO_G": "16", "SEED_TRAIN": "3"})
    rlvr = rlvr_config(cfg)
    assert rlvr.grpo_g == 16
    assert rlvr.seed == 3
    assert rlvr.base_model == cfg.base_model
    assert rlvr.max_seq_len == cfg.max_seq_len
    assert rlvr.qlora_bits == cfg.qlora_bits


def test_dummy_sft_records_match_builder_shape():
    records = dummy_sft_records()
    assert records
    for rec in records:
        assert set(rec) == {"image_b64", "user_text", "system", "assistant_json"}
        assert rec["system"] == SYSTEM_PROMPT
        assert rec["user_text"] == USER_PROMPT
        assert rec["image_b64"].startswith("iVBOR")
        parsed = parse(rec["assistant_json"])
        assert parsed is not None
        assert parsed.verdict == "FLAG"
        assert parsed.exceptions[0].type == "MATH_ERROR"


def test_trainer_kwargs_carry_seed():
    """R40 seed plumbing: trainer kwargs pass seed and data_seed from config,
    so a seed family is explicit rather than the library default."""
    from plumb_model.config import get_config
    kwargs = trainer_kwargs(False)
    assert kwargs["seed"] == get_config().seed_train
    assert kwargs["data_seed"] == get_config().seed_train


def test_trainer_kwargs_seed_follows_config_override():
    cfg = build_config({"SEED_TRAIN": "2"})
    kwargs = trainer_kwargs(False, cfg=cfg)
    assert kwargs["seed"] == 2
    assert kwargs["data_seed"] == 2
