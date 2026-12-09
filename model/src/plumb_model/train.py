"""SFT entry point (python -m plumb_model.train).

The module referenced by cloud/Dockerfile CMD and cloud/gcp_spot.sh. Runs
locally or in the Modal container. Consumes forge task JSONL, builds a
multimodal dataset (re-rendered pay-app images + chat template), and fine-tunes
Qwen2.5-VL-7B-Instruct with bf16 LoRA. Default target is extract-then-verify
(printed PayApplication JSON). `--smoke` caps to a few steps + save/reload.

Usage:
  python -m plumb_model.train --data forge/data/train.jsonl --smoke
  python -m plumb_model.train --data forge/data/train.jsonl --epochs 1 \
      --out /checkpoints/sft-extract
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import re
from dataclasses import replace
from io import BytesIO
from pathlib import Path

from .config import get_config
from .extract import IMAGE_MAX_SIDE, resize_image
from .train_config import lora_config, trainer_kwargs

_log = logging.getLogger(__name__)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _is_commit_sha(revision: str) -> bool:
    return bool(_COMMIT_SHA_RE.fullmatch(revision))


def resolve_base_revision(model_id: str, revision: str | None = None) -> str:
    """Resolve the base model to an immutable Hub commit SHA, or fail closed.

    Branch and tag names are mutable and therefore are not acceptable recipe
    pins.  When no explicit commit is supplied, ask the Hub for the model's
    current commit and use that commit for both processor and model loading.
    Resolution failure is a training error: writing no run is honest, while
    writing `base_revision: null` would make the adapter recipe unpinned.
    """
    if revision:
        revision = revision.lower()
        if not _is_commit_sha(revision):
            raise ValueError(
                "base revision must be an immutable full hex commit SHA, "
                f"not {revision!r}"
            )
        return revision
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to resolve an immutable base model revision"
        ) from exc
    try:
        info = HfApi().model_info(model_id)
    except Exception as exc:
        raise RuntimeError(
            f"could not resolve an immutable base revision for {model_id!r}; "
            "pass --base-revision with the full commit SHA"
        ) from exc
    sha = getattr(info, "sha", None)
    if not isinstance(sha, str):
        raise RuntimeError(f"Hub metadata for {model_id!r} carries no commit sha")
    sha = sha.lower()
    if not _is_commit_sha(sha):
        raise RuntimeError(
            f"Hub metadata for {model_id!r} carried mutable/invalid revision {sha!r}"
        )
    return sha


def training_metadata(*, seed: int, tasks_file: Path, base_model: str,
                      base_revision: str, render: str, epochs: int) -> dict:
    """Build the seeded-recipe metadata object after validating its pin."""
    base_revision = base_revision.lower()
    if not _is_commit_sha(base_revision):
        raise ValueError("training metadata requires a full commit-SHA base_revision")
    return {
        "seed": seed,
        "data_seed": seed,
        "data_sha256": hashlib.sha256(tasks_file.read_bytes()).hexdigest(),
        "base_model": base_model,
        "base_revision": base_revision,
        "render": render,
        "epochs": epochs,
    }


def records_from_tasks(tasks_file: Path, max_tasks: int | None = None,
                       target: str = "extract", render: str = "") -> list[dict]:
    """Convert forge task JSONL into multimodal SFT records.

    Each record is {image_bytes, prompt, response} where image_bytes is the
    re-rendered G702/G703 PNG (sha256 self-checked by dataset_builder).
    """
    from plumb_forge.schema import Task
    from .dataset_builder import build_record

    records = []
    for line in tasks_file.read_text().splitlines():
        if not line.strip():
            continue
        if max_tasks is not None and len(records) >= max_tasks:
            break
        task = Task.model_validate_json(line)
        rec = build_record(task, target=target, render=render)
        if rec is None:  # sha256 mismatch — skip, logged by builder
            continue
        records.append({
            "image_bytes": base64.b64decode(rec["image_b64"]),
            "prompt": rec["system"] + "\n\n" + rec["user_text"],
            "response": rec["assistant_json"],
        })
    return records


def _pil_image(image_bytes: bytes):
    from PIL import Image
    return Image.open(BytesIO(image_bytes)).convert("RGB")


def make_dataset(records: list[dict], processor,
                 image_max_side: int | None = None) -> list[dict]:
    """Build TRL vision-language rows of {"image", "prompt", "completion"}.

    Using TRL's prompt/completion split (rather than one messages list) makes
    the collator mask the loss to the assistant completion only — the model
    learns to emit the verdict JSON, not to echo the constant user prompt
    (Round 1 fix, see DECISIONS.md 2026-08-20). Rows follow
    DataCollatorForVisionLanguageModeling's documented format: an `image` key
    (the collator pops it into `images`) plus `prompt`/`completion` message
    lists. `image_max_side` downscales the longest side (smoke-only; real runs
    keep full resolution to match eval).
    """
    if not records:
        raise ValueError("no training records (data file missing or all "
                         "sha256 checks failed)")
    rows = []
    for rec in records:
        image = resize_image(_pil_image(rec["image_bytes"]),
                             image_max_side or IMAGE_MAX_SIDE)
        rows.append({
            "image": image,
            "prompt": [
                {"role": "user", "content": rec["prompt"]},
            ],
            "completion": [
                {"role": "assistant", "content": rec["response"]},
            ],
        })
    return rows


def train(smoke: bool = False, epochs: int = 1, data: str = "forge/data/train.jsonl",
          out: str = "/checkpoints/sft", resume: str = "",
          max_tasks: int | None = None, target: str = "extract",
          adapter: str = "", render: str = "", seed: int | None = None,
          base_revision: str | None = None) -> str:
    """bf16 LoRA SFT on the forge dataset. Returns the adapter path.

    Default target is extract (printed PayApplication JSON). Train and eval
    share IMAGE_MAX_SIDE=768. 7B fits bf16 LoRA on 24GB — no bitsandbytes
    unless --smoke still needs a shorter max_length.
    """
    from datasets import Dataset
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import LoraConfig, get_peft_model, PeftModel
    from trl import SFTTrainer, SFTConfig

    cfg = get_config()
    if seed is not None:
        cfg = replace(cfg, seed_train=seed)
    model_id = cfg.base_model
    pinned_base_revision = None
    if seed is not None or base_revision is not None:
        pinned_base_revision = resolve_base_revision(model_id, base_revision)
    tasks_file = Path(data)

    import gc as _gc
    from plumb_forge.schema import Task
    from .dataset_builder import build_record

    def row_from_task(task):
        rec = build_record(task, target=target, render=render)
        if rec is None:
            return None
        image = resize_image(_pil_image(base64.b64decode(rec["image_b64"])),
                             IMAGE_MAX_SIDE)
        # Extract: one prompt (EXTRACT_PROMPT). Verdict: system + user.
        prompt = rec["user_text"] if target == "extract" else (
            rec["system"] + "\n\n" + rec["user_text"])
        return {
            "image": image,
            "prompt": [{"role": "user", "content": prompt}],
            "completion": [{"role": "assistant", "content": rec["assistant_json"]}],
        }

    processor_kwargs = {"trust_remote_code": True}
    if pinned_base_revision is not None:
        processor_kwargs["revision"] = pinned_base_revision
    processor = AutoProcessor.from_pretrained(model_id, **processor_kwargs)
    chunks, chunk = [], []
    CHUNK = 256
    n = 0
    for line in tasks_file.read_text().splitlines():
        if not line.strip():
            continue
        if max_tasks is not None and n >= max_tasks:
            break
        task = Task.model_validate_json(line)
        row = row_from_task(task)
        if row is None:
            continue
        chunk.append(row)
        n += 1
        if len(chunk) >= CHUNK:
            chunks.append(Dataset.from_list(chunk))
            chunk = []
            _gc.collect()
    if chunk:
        chunks.append(Dataset.from_list(chunk))
    if not chunks:
        raise ValueError("dataset is empty — nothing to train on")
    from datasets import concatenate_datasets
    dataset = chunks[0] if len(chunks) == 1 else concatenate_datasets(chunks)
    _log.info("built %d records from %s target=%s", len(dataset), tasks_file,
              target)

    model_kwargs = {
        "device_map": "auto",
        "torch_dtype": "bfloat16",
        "trust_remote_code": True,
    }
    if pinned_base_revision is not None:
        model_kwargs["revision"] = pinned_base_revision
    model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
    model.config.use_cache = False
    if adapter:
        _log.info("continuing LoRA from %s", adapter)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(**lora_config(cfg)))

    kwargs = trainer_kwargs(smoke, cfg)
    kwargs["output_dir"] = out
    kwargs["num_train_epochs"] = 1 if smoke else epochs
    kwargs["max_steps"] = 4 if smoke else -1
    kwargs["logging_steps"] = 1 if smoke else 10
    kwargs["save_strategy"] = "no" if smoke else "steps"
    kwargs["report_to"] = "none"
    kwargs["optim"] = "adamw_torch"
    if smoke:
        kwargs["max_length"] = min(kwargs.get("max_length", 1 << 30), 1024)
        kwargs["per_device_train_batch_size"] = 1
        kwargs["gradient_accumulation_steps"] = 1
    else:
        kwargs["max_length"] = min(int(kwargs.get("max_length", 2048)), 2048)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                          "expandable_segments:True")

    _log.info("dataset cols=%s kwargs.keys=%s skip=%s",
              dataset.column_names, sorted(kwargs.keys()),
              kwargs.get("dataset_kwargs"))

    trainer = SFTTrainer(
        model=model, processing_class=processor,
        train_dataset=dataset,
        args=SFTConfig(**kwargs),
    )
    if resume:
        _log.info("resuming from %s", resume)
        trainer.train(resume_from_checkpoint=resume)
    else:
        trainer.train()

    final = f"{out}/final"
    trainer.save_model(final)
    if seed is not None:
        if pinned_base_revision is None:
            raise RuntimeError("seeded training requires a pinned immutable base revision")
        meta = training_metadata(
            seed=seed,
            tasks_file=tasks_file,
            base_model=model_id,
            base_revision=pinned_base_revision,
            render=render,
            epochs=epochs,
        )
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "plumb_train.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    if smoke:
        PeftModel.from_pretrained(model, final)
        _log.info("SMOKE OK: bf16 LoRA, vision forward pass, train step, "
                  "save/reload round-trip")
        return "SMOKE OK"
    _log.info("TRAIN DONE -> %s", final)
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description="Plumb LoRA SFT (python -m plumb_model.train)")
    ap.add_argument("--data", default="forge/data/train.jsonl",
                    help="forge task JSONL (default: forge/data/train.jsonl)")
    ap.add_argument("--smoke", action="store_true",
                    help="max_steps=4 + save/reload round-trip")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--base-revision", default=None,
                    help="immutable full commit SHA of the base model; when omitted, "
                         "seeded runs resolve the Hub commit and fail if it cannot be resolved")
    ap.add_argument("--out", default="/checkpoints/sft")
    ap.add_argument("--resume", default="", help="checkpoint dir to resume from")
    ap.add_argument("--adapter", default="",
                    help="existing LoRA dir to continue training from")
    ap.add_argument("--max-tasks", type=int, default=None,
                    help="cap records for quick local runs")
    ap.add_argument("--target", choices=["extract", "verdict"], default="extract")
    ap.add_argument("--render", choices=["view", "official"], default="view",
                    help="image to train on for --target extract; 'official' "
                         "is the sha256-locked scan deployment actually sees")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = train(smoke=args.smoke, epochs=args.epochs, data=args.data,
                   out=args.out, resume=args.resume, max_tasks=args.max_tasks,
                   target=args.target, adapter=args.adapter,
                   render=args.render, seed=args.seed,
                   base_revision=args.base_revision)
    print(result)


if __name__ == "__main__":
    main()