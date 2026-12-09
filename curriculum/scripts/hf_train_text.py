#!/usr/bin/env python3
"""Non-executed CUDA/LoRA training recipe skeleton for PLUMB-V07-CONFIRM.

This file is protocol preparation, not a training run.  It intentionally does
not download model weights.  An authorized AWS run must supply explicit pinned
arguments; until then `--print-config` is the only side-effect-free mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SYSTEM_PROMPT_TEXT = "Return exactly one JSON array of exceptions, or [] for a clean form."
RECIPE = {
    "method": "transformers+peft LoRA, bf16, CUDA",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_layers": "last 16",
    "learning_rate": 1e-5,
    "epochs": 8,
    "max_sequence_length": 2048,
    "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT_TEXT.encode()).hexdigest(),
    "raw_output_handling": "store raw completion verbatim; parse separately; never repair unparseable output",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-repo", help="required pinned base model repository id")
    ap.add_argument("--base-revision", help="required pinned base model commit")
    ap.add_argument("--train-file", type=Path)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--print-config", action="store_true")
    o = ap.parse_args()
    cfg = dict(RECIPE)
    cfg.update({
        "base_repo": o.base_repo,
        "base_revision": o.base_revision,
        "train_file": str(o.train_file) if o.train_file else None,
        "seed": o.seed,
        "out_dir": str(o.out_dir) if o.out_dir else None,
    })
    if o.print_config:
        print(json.dumps(cfg, indent=2, sort_keys=True))
        return 0
    missing = [k for k in ("base_repo", "base_revision", "train_file", "seed", "out_dir") if cfg[k] in (None, "")]
    if missing:
        ap.error("refusing training without explicit pinned arguments: " + ", ".join(missing))
    raise SystemExit(
        "REFUSED: this wave performs no training and downloads no weights; "
        "run only inside the authorized AWS post-freeze protocol"
    )


if __name__ == "__main__":
    main()
