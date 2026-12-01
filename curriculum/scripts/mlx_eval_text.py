#!/usr/bin/env python3
"""Path-A eval: text object-level policy on the held-out seed-777 benchmark.

Loads a base model + LoRA adapter (or base only), generates a verdict JSON for
each benchmark task's text rendering, and scores with the SAME forge oracle +
CONTRACTS scoring used by the image path (plumb_model.schema.parse ->
to_forge_verdict -> plumb_forge.score.score_predictions). Outputs a summary
(severity-weighted recall, precision, parse rate, high-severity recall) and a
per-prediction artifact.

Gold version: the eval records must be built by
`plumb_curriculum.textdata.build_eval_records`, which recomputes
`expected_forge` from the oracle and stamps `benchmark_version`. Records
without the current stamp are refused, every scored row and the artifact
carry the stamp, and `--resume` refuses an artifact scored under another
version (`plumb_curriculum.evalrun`).

  uv run --python .venv/bin/python python scripts/mlx_eval_text.py \
      --adapter adapters/text-ornith --run ornith --limit 1000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--adapter", default=None, help="adapter dir (None = base model)")
    ap.add_argument("--eval-file", required=True, help="text eval records JSONL")
    ap.add_argument("--run", default="base")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--out-dir", default="data/eval")
    ap.add_argument("--resume", action="store_true",
                    help="skip tasks already scored in the existing artifact")
    opts = ap.parse_args()

    from mlx_lm.generate import generate
    from mlx_lm.lora import load
    from mlx_lm.sample_utils import make_sampler

    from plumb_model.benchmark_eval import to_forge_verdict
    from plumb_model.schema import parse as parse_verdict
    from plumb_forge.schema import Verdict
    from plumb_forge.score import score_predictions
    from plumb_curriculum.evalrun import (
        build_artifact, load_eval_records, load_resume, prediction_row,
        scored_row)
    from plumb_curriculum.textdata import SYSTEM_PROMPT_TEXT

    # Raises if the records are not stamped with the current benchmark
    # version (their expected_forge would be stale gold).
    recs = load_eval_records(opts.eval_file, opts.limit)

    done_ids = set()
    artifact_path = Path(opts.out_dir) / f"eval-{opts.run}.json"
    # Raises if the artifact was scored under another benchmark version.
    old = load_resume(artifact_path) if opts.resume else None
    if old is not None:
        done_ids = {o["task_id"] for o in old.get("per_prediction", [])}
        print(f"[resume] skipping {len(done_ids)} already-scored tasks")
    recs = [r for r in recs if r["task_id"] not in done_ids]

    model, tokenizer = load(opts.base_model, adapter_path=opts.adapter,
                            tokenizer_config={"trust_remote_code": True})
    for attr in ("has_thinking", "enable_thinking"):
        if hasattr(tokenizer, attr):
            setattr(tokenizer, attr, False)

    results: list[dict] = []
    outputs: list[dict] = []
    t0 = time.perf_counter()
    for i, rec in enumerate(recs):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_TEXT},
            {"role": "user", "content": rec["text"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False,
            return_dict=False)
        text = generate(model, tokenizer, prompt, max_tokens=opts.max_new_tokens,
                        sampler=make_sampler(temp=0.0))
        expected = Verdict.model_validate(rec["expected_forge"])
        pred_forge = to_forge_verdict(parse_verdict(text))
        score = score_predictions(expected, pred_forge)
        results.append(scored_row(score))
        outputs.append(prediction_row(
            rec, score,
            n_pred=len(pred_forge.exceptions) if pred_forge else 0,
            n_exp=len(expected.exceptions)))
        if (i + 1) % 50 == 0:
            print(f"[eval] {i+1}/{len(recs)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    artifact = build_artifact(opts.run, opts.base_model, opts.adapter,
                              results, outputs, old)
    summary = artifact["metrics"]
    out_dir = Path(opts.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")

    print("=" * 60)
    print(f"run={opts.run} n={len(recs)} adapter={opts.adapter} "
          f"benchmark_version={artifact['benchmark_version']}")
    for k, v in summary.items():
        print(f"  {k:28s} {v:.4f}" if isinstance(v, float) else f"  {k:28s} {v}")
    print(f"artifact -> {artifact_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
