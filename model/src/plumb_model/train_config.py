"""SFT/RLVR train settings, unit-testable without Modal or torch.

Driven by plumb_model.config. SFT runs QLoRA 4-bit in the cloud (cloud/
Dockerfile installs the `ml` deps); the kwargs here are what the trainer
reads, and `smoke` caps steps so a tiny run validates the stack on a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config, get_config
from .schema import SYSTEM_PROMPT

SMOKE_MAX_STEPS = 4

USER_PROMPT = (
    "Review the attached G702/G703 pay application image. Recompute every "
    "line's arithmetic and tie the G702 summary to the G703 schedule of "
    "values, retainage, prior payments, change orders, and waivers. "
    "Emit only the verdict JSON."
)


def trainer_kwargs(smoke: bool, cfg: Config | None = None) -> dict:
    cfg = cfg or get_config()
    return {
        "output_dir": "/checkpoints/sft",
        "max_length": cfg.max_seq_len,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "bf16": True,
        "logging_steps": 10,
        "num_train_epochs": 1,
        "max_steps": SMOKE_MAX_STEPS if smoke else -1,
        # Round 1 (DECISIONS.md 2026-08-20): compute loss on assistant tokens
        # only so the model learns to emit the verdict JSON, not to echo the
        # constant user prompt. Works with the prompt/completion dataset rows
        # make_dataset emits. skip_prepare_dataset is a no-op for vision rows
        # (TRL auto-treats them as on-the-fly), kept for clarity.
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "completion_only_loss": True,
        # Registered seed plumbing (issue #23, R40): before this, neither key
        # was passed and every adapter trained on the library default seed,
        # so two runs of one recipe were not a seed family. A2's three seeds
        # are explicit; A2-pub's is the library default of its day.
        "seed": cfg.seed_train,
        "data_seed": cfg.seed_train,
    }


def lora_config(cfg: Config | None = None) -> dict:
    cfg = cfg or get_config()
    return {
        "r": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "target_modules": "all-linear",
        "task_type": "CAUSAL_LM",
        "use_rslora": True,
    }


@dataclass
class RLVRConfig:
    base_model: str
    grpo_g: int
    max_seq_len: int
    seed: int
    qlora_bits: int
    lora_rank: int


def rlvr_config(cfg: Config | None = None) -> RLVRConfig:
    cfg = cfg or get_config()
    return RLVRConfig(
        base_model=cfg.base_model,
        grpo_g=cfg.grpo_g,
        max_seq_len=cfg.max_seq_len,
        seed=cfg.seed_train,
        qlora_bits=cfg.qlora_bits,
        lora_rank=cfg.lora_rank,
    )


def dummy_sft_records() -> list[dict]:
    """Records in the exact shape dataset_builder.build_record emits."""
    return [
        {
            "image_b64": (
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42m"
                "Nk+A8AAQUBAScY42YAAAAASUVORK5CYII="
            ),
            "user_text": USER_PROMPT,
            "system": SYSTEM_PROMPT,
            "assistant_json": (
                '{"verdict":"FLAG","exceptions":[{"type":"MATH_ERROR",'
                '"severity":"HIGH","line":"Concrete - Foundation",'
                '"observed":"this-period 1,250; cumulative 9,750; prior 8,250",'
                '"corrected":"this-period 1,500","citation":"G703 line 1",'
                '"correction":"restate this-period as 1,500"}]}'
            ),
        }
    ]
