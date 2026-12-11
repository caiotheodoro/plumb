#!/usr/bin/env python3
"""CUDA/transformers port of the frozen Path-A text SFT recipe.

This is the real AWS training entry point for PLUMB-V07-CONFIRM.  It is kept
importable without torch/transformers/peft so repository validation never
downloads weights or starts training.  The implementation is executed only by
the authorized post-freeze AWS lane; nothing in repository validation invokes
it.

Recipe surface: bf16 Qwen3-1.7B, LoRA rank 16 / alpha 32 / dropout 0.05 on
the last 16 transformer layers, lr 1e-5, 8 epochs, batch 4, max sequence
2048, and the canonical SYSTEM_PROMPT_TEXT byte-for-byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from plumb_curriculum.textdata import SYSTEM_PROMPT_TEXT

RECIPE = {
    "method": "transformers+peft LoRA, bf16, CUDA",
    "base_model_repo": "Qwen/Qwen3-1.7B",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_layers": "last 16",
    "learning_rate": 1e-5,
    "epochs": 8,
    "batch_size": 4,
    "max_sequence_length": 2048,
    "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT_TEXT.encode()).hexdigest(),
    "raw_output_handling": "training writes adapter weights and train_summary.json only; evaluation owns raw completions",
}
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def _chat_ids(tokenizer, messages: list[dict[str, str]], *, generation_prompt: bool) -> list[int]:
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": generation_prompt,
        "return_dict": False,
    }
    try:
        return list(tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs))
    except TypeError:
        return list(tokenizer.apply_chat_template(messages, **kwargs))


class MessageDataset:
    """Tokenized mlx-style messages rows with loss masked to the assistant turn."""

    def __init__(self, path: Path, tokenizer, max_length: int):
        self.rows = []
        for row in _read_jsonl(path):
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                raise ValueError(f"{path}: every row must be a system/user/assistant messages row")
            if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"{path}: messages roles must be system/user/assistant")
            if messages[0].get("content") != SYSTEM_PROMPT_TEXT:
                raise ValueError(f"{path}: system prompt differs from the canonical pinned prompt")
            full = _chat_ids(tokenizer, messages, generation_prompt=False)
            prompt = _chat_ids(tokenizer, messages[:2], generation_prompt=True)
            if len(full) > max_length:
                raise ValueError(f"{path}: row exceeds max sequence length {max_length}")
            if full[: len(prompt)] != prompt or len(full) <= len(prompt):
                raise ValueError(f"{path}: chat template is not a strict prompt-prefix encoding")
            labels = [-100] * len(prompt) + full[len(prompt):]
            self.rows.append({"input_ids": full, "labels": labels})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, list[int]]:
        return self.rows[i]


class CausalCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch
        width = max(len(x["input_ids"]) for x in features)
        input_ids, labels, attention = [], [], []
        for row in features:
            pad = width - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [self.pad_id] * pad)
            labels.append(row["labels"] + [-100] * pad)
            attention.append([1] * len(row["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


def train(opts: argparse.Namespace) -> dict[str, Any]:
    """Run the pinned training recipe.  Imports are deliberately local."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the v0.7 text recipe runs only on the authorized AWS GPU host")
    torch.manual_seed(opts.seed)
    np.random.seed(opts.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opts.seed)

    tokenizer = AutoTokenizer.from_pretrained(
        opts.base_repo, revision=opts.base_revision, trust_remote_code=True,
    )
    for attr in ("has_thinking", "enable_thinking"):
        if hasattr(tokenizer, attr):
            setattr(tokenizer, attr, False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        opts.base_repo,
        revision=opts.base_revision,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    total_layers = int(model.config.num_hidden_layers)
    if total_layers < opts.num_layers:
        raise ValueError(f"base model has {total_layers} layers, cannot adapt the last {opts.num_layers}")
    lora = LoraConfig(
        r=opts.rank,
        lora_alpha=opts.alpha,
        lora_dropout=opts.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
        layers_to_transform=list(range(total_layers - opts.num_layers, total_layers)),
    )
    model = get_peft_model(model, lora)
    model.cuda()

    data_dir = Path(opts.data_dir)
    train_ds = MessageDataset(data_dir / "train.jsonl", tokenizer, opts.max_seq_length)
    valid_ds = MessageDataset(data_dir / "valid.jsonl", tokenizer, opts.max_seq_length)
    collator = CausalCollator(int(tokenizer.pad_token_id))
    import inspect
    eval_key = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters else "evaluation_strategy"
    training_kwargs = {
        "output_dir": opts.out_dir,
        "num_train_epochs": opts.epochs,
        "per_device_train_batch_size": opts.batch_size,
        "per_device_eval_batch_size": opts.batch_size,
        "learning_rate": opts.learning_rate,
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "logging_steps": 10,
        eval_key: "epoch",
        "save_strategy": "no",
        "bf16": True,
        "seed": opts.seed,
        "data_seed": opts.seed,
        "report_to": [],
        "remove_unused_columns": False,
        "gradient_checkpointing": bool(opts.grad_checkpoint),
    }
    args = TrainingArguments(**training_kwargs)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=valid_ds, data_collator=collator)
    t0 = time.perf_counter()
    result = trainer.train()
    wall = time.perf_counter() - t0

    out = Path(opts.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    summary = {
        "base_repo": opts.base_repo,
        "base_revision": opts.base_revision,
        "seed": opts.seed,
        "recipe": {
            "rank": opts.rank, "alpha": opts.alpha, "dropout": opts.dropout,
            "layers": f"last {opts.num_layers}", "learning_rate": opts.learning_rate,
            "epochs": opts.epochs, "batch_size": opts.batch_size,
            "max_sequence_length": opts.max_seq_length,
        },
        "n_train_rows": len(train_ds),
        "n_valid_rows": len(valid_ds),
        "train_messages_sha256": hashlib.sha256((data_dir / "train.jsonl").read_bytes()).hexdigest(),
        "valid_messages_sha256": hashlib.sha256((data_dir / "valid.jsonl").read_bytes()).hexdigest(),
        "train_result": dict(result.metrics),
        "wall_seconds": round(wall, 3),
        "cuda_max_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "system_prompt_sha256": RECIPE["system_prompt_sha256"],
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-repo", default=RECIPE["base_model_repo"])
    ap.add_argument("--base-revision", help="pinned base model commit; no floating revision")
    ap.add_argument("--data-dir", help="directory containing train.jsonl and valid.jsonl in messages format")
    ap.add_argument("--seed", type=int, required=False)
    ap.add_argument("--out-dir")
    ap.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    ap.add_argument("--rank", type=int, default=RECIPE["lora_rank"])
    ap.add_argument("--alpha", type=float, default=RECIPE["lora_alpha"])
    ap.add_argument("--dropout", type=float, default=RECIPE["lora_dropout"])
    ap.add_argument("--batch-size", type=int, default=RECIPE["batch_size"])
    ap.add_argument("--learning-rate", type=float, default=RECIPE["learning_rate"])
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--max-seq-length", type=int, default=RECIPE["max_sequence_length"])
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--print-config", action="store_true")
    o = ap.parse_args()
    cfg = dict(RECIPE)
    cfg.update({
        "base_repo": o.base_repo,
        "base_revision": o.base_revision,
        "data_dir": o.data_dir,
        "seed": o.seed,
        "out_dir": o.out_dir,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    if o.print_config:
        print(json.dumps(cfg, indent=2, sort_keys=True))
        return 0
    missing = [k for k in ("base_revision", "data_dir", "seed", "out_dir") if cfg[k] in (None, "")]
    if missing:
        ap.error("refusing training without explicit pinned arguments: " + ", ".join(missing))
    train(o)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
