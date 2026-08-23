"""Plumb model config: .env loader + typed Config (stdlib only).

Load order: defaults < repo-root .env < process env. All keys in .env.example
are exposed; unknown keys are ignored. Tests can build a Config directly via
`build_config(overrides)` without touching the process env.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]

DEFAULTS: dict[str, str] = {
    "BASE_MODEL": "Qwen/Qwen2.5-VL-7B-Instruct",
    "BASE_MODEL_FALLBACK": "Qwen/Qwen2.5-VL-7B-Instruct",
    "FRONTIER_MODELS": "Qwen/Qwen3.8-2.4T-A95B,deepseek-v4-flash",
    "HF_TOKEN": "",
    "LORA_RANK": "32",
    "LORA_ALPHA": "64",
    "LORA_DROPOUT": "0.05",
    "QLORA_BITS": "4",
    "MAX_SEQ_LEN": "4096",
    "GRPO_G": "8",
    "SEED_TRAIN": "7",
    "SEED_BENCH": "777",
    "EVAL_OUT_DIR": "out",
    "LLM_BASE_URL": "",
    "LLM_API_KEY": "",
    "QWEN_BASE_URL": "",
    "QWEN_API_KEY": "",
    "DEEPSEEK_BASE_URL": "",
    "DEEPSEEK_API_KEY": "",
    "MODEL_BASE_URL": "",
    "MODEL_API_KEY": "",
    "MODAL_PROFILE": "your-modal-profile",
    "MODAL_ENV": "plumb",
    "MODAL_VOLUME": "plumb-checkpoints",
    "GCP_PROJECT": "your-gcp-project",
    "GCP_REGION": "us-central1",
    "GCP_ZONE": "us-central1-a",
    "GCP_MACHINE": "g2-standard-12",
}

_CONFIG_CACHE: "Config | None" = None


def _default_env_path() -> Path:
    return _REPO_ROOT / ".env"


def load_env(path: Path) -> dict[str, str]:
    """Parse a dotenv-style file into a dict (stdlib only)."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            out[key] = value
    return out


def _coerce_int(raw: str, default: int) -> int:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _coerce_float(raw: str, default: float) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


@dataclass
class Config:
    base_model: str
    base_model_fallback: str
    frontier_models: list[str]
    hf_token: str
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    qlora_bits: int
    max_seq_len: int
    grpo_g: int
    seed_train: int
    seed_bench: int
    eval_out_dir: Path
    llm_base_url: str = ""
    llm_api_key: str = ""
    qwen_base_url: str = ""
    qwen_api_key: str = ""
    deepseek_base_url: str = ""
    deepseek_api_key: str = ""
    model_base_url: str = ""
    model_api_key: str = ""
    modal_profile: str = ""
    modal_env: str = ""
    modal_volume: str = ""
    gcp_project: str = ""
    gcp_region: str = ""
    gcp_zone: str = ""
    gcp_machine: str = ""
    raw: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, env: dict[str, str]) -> "Config":
        return cls(
            base_model=env.get("BASE_MODEL", ""),
            base_model_fallback=env.get("BASE_MODEL_FALLBACK", ""),
            frontier_models=[m.strip() for m in env.get("FRONTIER_MODELS", "").split(",") if m.strip()],
            hf_token=env.get("HF_TOKEN", ""),
            lora_rank=_coerce_int(env.get("LORA_RANK", ""), 32),
            lora_alpha=_coerce_int(env.get("LORA_ALPHA", ""), 64),
            lora_dropout=_coerce_float(env.get("LORA_DROPOUT", ""), 0.05),
            qlora_bits=_coerce_int(env.get("QLORA_BITS", ""), 4),
            max_seq_len=_coerce_int(env.get("MAX_SEQ_LEN", ""), 4096),
            grpo_g=_coerce_int(env.get("GRPO_G", ""), 8),
            seed_train=_coerce_int(env.get("SEED_TRAIN", ""), 7),
            seed_bench=_coerce_int(env.get("SEED_BENCH", ""), 777),
            eval_out_dir=Path(env.get("EVAL_OUT_DIR", "out")),
            llm_base_url=env.get("LLM_BASE_URL", ""),
            llm_api_key=env.get("LLM_API_KEY", ""),
            qwen_base_url=env.get("QWEN_BASE_URL", ""),
            qwen_api_key=env.get("QWEN_API_KEY", ""),
            deepseek_base_url=env.get("DEEPSEEK_BASE_URL", ""),
            deepseek_api_key=env.get("DEEPSEEK_API_KEY", ""),
            model_base_url=env.get("MODEL_BASE_URL", ""),
            model_api_key=env.get("MODEL_API_KEY", ""),
            modal_profile=env.get("MODAL_PROFILE", ""),
            modal_env=env.get("MODAL_ENV", ""),
            modal_volume=env.get("MODAL_VOLUME", ""),
            gcp_project=env.get("GCP_PROJECT", ""),
            gcp_region=env.get("GCP_REGION", ""),
            gcp_zone=env.get("GCP_ZONE", ""),
            gcp_machine=env.get("GCP_MACHINE", ""),
            raw=dict(env),
        )


def build_config(overrides: dict[str, str] | None = None) -> Config:
    """Resolve defaults <.env < overrides (or process env when None)."""
    env = dict(DEFAULTS)
    env.update(load_env(_default_env_path()))
    source = os.environ if overrides is None else overrides
    for key in DEFAULTS:
        if key in source:
            env[key] = source[key]
    if overrides is not None:
        for key in overrides:
            if key not in DEFAULTS:
                env[key] = overrides[key]
    return Config.from_mapping(env)


def reset_config() -> None:
    global _CONFIG_CACHE
    _CONFIG_CACHE = None


def get_config() -> Config:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None:
        _CONFIG_CACHE = build_config()
    return _CONFIG_CACHE
