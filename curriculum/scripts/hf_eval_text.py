#!/usr/bin/env python3
"""Non-executed greedy CUDA evaluation recipe skeleton for v0.7.

Raw completions must be preserved verbatim and scored separately.  This wave
performs no inference and downloads no adapter or base-model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json

SYSTEM_PROMPT_TEXT = "Return exactly one JSON array of exceptions, or [] for a clean form."
EVAL_RECIPE = {
    "decoding": "greedy",
    "max_new_tokens": 300,
    "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT_TEXT.encode()).hexdigest(),
    "raw_output_handling": "archive raw completion per task; store parsed exceptions separately",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-repo")
    ap.add_argument("--base-revision")
    ap.add_argument("--adapter")
    ap.add_argument("--eval-file")
    ap.add_argument("--out")
    ap.add_argument("--print-config", action="store_true")
    o = ap.parse_args()
    if o.print_config:
        print(json.dumps(EVAL_RECIPE, indent=2, sort_keys=True))
        return 0
    missing = [
        name
        for name, value in {
            "base-repo": o.base_repo,
            "base-revision": o.base_revision,
            "adapter": o.adapter,
            "eval-file": o.eval_file,
            "out": o.out,
        }.items()
        if not value
    ]
    if missing:
        ap.error("refusing evaluation without explicit pinned arguments: " + ", ".join(missing))
    raise SystemExit("REFUSED: this wave performs no inference and downloads no weights")


if __name__ == "__main__":
    main()
