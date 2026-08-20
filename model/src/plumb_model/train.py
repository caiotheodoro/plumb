"""QLoRA SFT entry point (python -m plumb_model.train).

The module referenced by cloud/Dockerfile CMD and cloud/gcp_spot.sh. Runs
locally or in the Modal container. Consumes forge task JSONL, builds a
multimodal dataset (re-rendered pay-app images + chat template), and fine-tunes
Qwen3.8-27B with QLoRA 4-bit. `--smoke` caps to a few steps and 4-bit is always
on (L4 24GB cannot hold the 28B VL model in bf16).

Usage:
  python -m plumb_model.train --data forge/data/train.jsonl --smoke
  python -m plumb_model.train --data forge/data/train.jsonl --epochs 3 \
      --out /checkpoints/sft
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
from io import BytesIO
from pathlib import Path

from .config import get_config
from .train_config import lora_config, trainer_kwargs

_log = logging.getLogger(__name__)


def records_from_tasks(tasks_file: Path, max_tasks: int | None = None) -> list[dict]:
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
        rec = build_record(task)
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
    """Build TRL vision-language rows of {"image", "messages"}.

    Rows follow TRL's DataCollatorForVisionLanguageModeling documented format:
    an `image` key holding the PIL image (the collator pops it into `images`)
    plus a `messages` key whose content is plain text. TRL's
    `prepare_multimodal_messages` injects the image placeholder before the
    first user turn and fills it from `images`. `image_max_side` downscales the
    longest side (used by --smoke to cut vision-token memory on the 24GB L4).
    Empty input raises so a misconfigured run fails loudly.
    """
    if not records:
        raise ValueError("no training records (data file missing or all "
                         "sha256 checks failed)")
    rows = []
    for rec in records:
        image = _pil_image(rec["image_bytes"])
        if image_max_side and max(image.size) > image_max_side:
            w, h = image.size
            scale = image_max_side / max(w, h)
            image = image.resize((max(1, int(w * scale)),
                                  max(1, int(h * scale))))
        rows.append({
            "image": image,
            "messages": [
                {"role": "user", "content": rec["prompt"]},
                {"role": "assistant", "content": rec["response"]},
            ],
        })
    return rows


def train(smoke: bool = False, epochs: int = 2, data: str = "forge/data/train.jsonl",
          out: str = "/checkpoints/sft", resume: str = "",
          max_tasks: int | None = None) -> str:
    """QLoRA SFT on the forge dataset. Returns the adapter path.

    All heavy imports are lazy so `python -m plumb_model.train --help` and
    unit tests run without torch.
    """
    from datasets import Dataset
    from transformers import (AutoModelForMultimodalLM, AutoProcessor,
                              BitsAndBytesConfig)
    from peft import LoraConfig, get_peft_model, PeftModel
    from trl import SFTTrainer, SFTConfig

    cfg = get_config()
    model_id = cfg.base_model
    tasks_file = Path(data)
    records = records_from_tasks(tasks_file, max_tasks=max_tasks)
    _log.info("built %d records from %s", len(records), tasks_file)

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    rows = make_dataset(records, processor,
                        image_max_side=(256 if smoke else None))
    dataset = Dataset.from_list(rows)
    if len(dataset) == 0:
        raise ValueError("dataset is empty — nothing to train on")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,  # QLoRA: never full bf16 on an L4
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="bfloat16",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, device_map="auto", torch_dtype="bfloat16",
        quantization_config=bnb, trust_remote_code=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(**lora_config(cfg)))

    kwargs = trainer_kwargs(smoke, cfg)
    kwargs["output_dir"] = out
    kwargs["num_train_epochs"] = 1 if smoke else epochs
    kwargs["max_steps"] = 4 if smoke else -1
    kwargs["logging_steps"] = 1 if smoke else 10
    kwargs["save_strategy"] = "no" if smoke else "steps"
    kwargs["report_to"] = "none"
    if smoke:
        kwargs["max_length"] = min(kwargs.get("max_length", 1 << 30), 384)
        kwargs["per_device_train_batch_size"] = 1
        kwargs["gradient_accumulation_steps"] = 1
        kwargs["optim"] = "adamw_8bit"  # 8-bit optimizer frees VRAM on the L4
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
    if smoke:
        PeftModel.from_pretrained(model, final)  # save -> reload round-trip
        _log.info("SMOKE OK: 4-bit load, vision forward pass, train step, "
                  "save/reload round-trip")
        return "SMOKE OK"
    _log.info("TRAIN DONE -> %s", final)
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description="Plumb QLoRA SFT (python -m plumb_model.train)")
    ap.add_argument("--data", default="forge/data/train.jsonl",
                    help="forge task JSONL (default: forge/data/train.jsonl)")
    ap.add_argument("--smoke", action="store_true",
                    help="4-bit + max_steps=4 + save/reload round-trip (DeltaNet gate)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--out", default="/checkpoints/sft")
    ap.add_argument("--resume", default="", help="checkpoint dir to resume from")
    ap.add_argument("--max-tasks", type=int, default=None,
                    help="cap records for quick local runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = train(smoke=args.smoke, epochs=args.epochs, data=args.data,
                   out=args.out, resume=args.resume, max_tasks=args.max_tasks)
    print(result)


if __name__ == "__main__":
    main()