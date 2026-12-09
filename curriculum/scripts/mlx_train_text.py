#!/usr/bin/env python3
"""MLX-LoRA SFT of the Path-A text object-level policy (ReconForge pattern).

Trains a small text model (default mlx-community/Qwen3-1.7B-4bit) on one of
the curriculum text datasets (messages format) so the hand-seeded / Ornith /
blended comparison holds the model + oracle + benchmark fixed and only the
training distribution varies.

  uv run --python .venv/bin/python python scripts/mlx_train_text.py \
      --data-dir data/text-handseeded --out-dir adapters/text-handseeded \
      --epochs 8
"""

from __future__ import annotations

import argparse
import json
import time
import types
from pathlib import Path

DEFAULT_BASE = "mlx-community/Qwen3-1.7B-4bit"

CONFIG_DEFAULTS = {
    "train": True, "test": False, "fine_tune_type": "lora",
    "optimizer": "adamw", "seed": 7, "num_layers": 16, "batch_size": 4,
    "iters": 100, "val_batches": -1, "learning_rate": 1e-5,
    "steps_per_report": 10, "steps_per_eval": 50, "resume_adapter_file": None,
    "adapter_path": "adapters/lora", "save_every": 50, "max_seq_length": 2048,
    "grad_checkpoint": False, "grad_accumulation_steps": 1,
    "clear_cache_threshold": 0, "lr_schedule": None, "mask_prompt": False,
    "report_to": None, "project_name": None,
    "optimizer_config": {"adam": {}, "adamw": {}, "muon": {}, "sgd": {}, "adafactor": {}},
    "lora_parameters": {"rank": 16, "dropout": 0.05, "scale": 2.0},
    "quantization": None,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=DEFAULT_BASE)
    ap.add_argument("--data-dir", required=True, help="dir with train.jsonl + valid.jsonl")
    ap.add_argument("--out-dir", default="adapters/lora")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--clear-cache-threshold", type=str, default="1g",
                    help="clear MLX allocator cache above this size (e.g. 1g)")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="recompute activations in backward to cut memory")
    ap.add_argument("--seed", type=int, default=7)
    opts = ap.parse_args()

    import mlx.core as mx
    from mlx_lm.lora import load, load_dataset, train_model
    from mlx_lm.tuner.datasets import CacheDataset
    from mlx_lm.tuner.trainer import evaluate

    n_train = sum(1 for _ in open(Path(opts.data_dir) / "train.jsonl"))
    iters = max(10, round(opts.epochs * n_train / opts.batch_size))

    args_dict = dict(CONFIG_DEFAULTS)
    args_dict.update({
        "model": opts.base_model, "data": opts.data_dir, "iters": iters,
        "batch_size": opts.batch_size, "learning_rate": opts.learning_rate,
        "num_layers": opts.num_layers, "max_seq_length": opts.max_seq_length,
        "seed": opts.seed, "save_every": 50, "steps_per_eval": min(50, iters),
        "adapter_path": opts.out_dir,
        "grad_checkpoint": opts.grad_checkpoint,
        "lora_parameters": {"rank": opts.rank, "dropout": opts.dropout,
                            "scale": opts.alpha / opts.rank},
    })
    if opts.clear_cache_threshold:
        args_dict["clear_cache_threshold"] = _parse_size(opts.clear_cache_threshold)
    args = types.SimpleNamespace(**args_dict)
    mx.random.seed(args.seed)

    print(f"[train] base={opts.base_model} n_train={n_train} epochs={opts.epochs} "
          f"iters={iters} -> {opts.out_dir}", flush=True)
    model, tokenizer = load(opts.base_model,
                            tokenizer_config={"trust_remote_code": True})
    for attr in ("has_thinking", "enable_thinking"):
        if hasattr(tokenizer, attr):
            setattr(tokenizer, attr, False)

    train_set, valid_set, _ = load_dataset(args, tokenizer)
    print(f"[train] loaded train={len(train_set)} valid={len(valid_set)}", flush=True)
    t0 = time.perf_counter()
    train_model(args, model, train_set, valid_set)
    wall = time.perf_counter() - t0
    val_loss = evaluate(model=model, dataset=CacheDataset(valid_set),
                        batch_size=args.batch_size, num_batches=args.val_batches,
                        max_seq_length=args.max_seq_length)
    peak_gb = mx.get_peak_memory() / 1e9
    summary = {"base": opts.base_model, "adapter_path": opts.out_dir,
               "iters": iters, "epochs": opts.epochs, "n_train": n_train,
               "final_val_loss": float(val_loss), "wall_seconds": round(wall, 1),
               "peak_memory_gb": round(peak_gb, 2)}
    Path(opts.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(opts.out_dir) / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"[train] val_loss={val_loss:.4f} wall={wall:.0f}s peak={peak_gb:.2f}GB", flush=True)
    return 0


def _parse_size(spec: str) -> int:
    spec = spec.strip().lower()
    if spec.endswith("g"):
        return int(float(spec[:-1]) * 1e9)
    if spec.endswith("m"):
        return int(float(spec[:-1]) * 1e6)
    return int(spec)


if __name__ == "__main__":
    raise SystemExit(main())
