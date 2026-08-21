#!/usr/bin/env python3
"""Path-A eval: text object-level policy on the held-out seed-777 benchmark.

Loads a base model + LoRA adapter (or base only), generates a verdict JSON for
each benchmark task's text rendering, and scores with the SAME forge oracle +
CONTRACTS scoring used by the image path (plumb_model.schema.parse ->
to_forge_verdict -> plumb_forge.score.score_predictions). Outputs a summary
(severity-weighted recall, precision, parse rate, high-severity recall) and a
per-prediction artifact.

  uv run --python .venv/bin/python python scripts/mlx_eval_text.py \
      --adapter adapters/text-ornith --run ornith --limit 1000
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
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
    from plumb_forge.score import score_predictions, summarize
    from plumb_curriculum.textdata import SYSTEM_PROMPT_TEXT

    recs = [json.loads(l) for l in open(opts.eval_file) if l.strip()]
    if opts.limit:
        recs = recs[:opts.limit]

    done_ids = set()
    artifact_path = Path(opts.out_dir) / f"eval-{opts.run}.json"
    if opts.resume and artifact_path.exists():
        old = json.loads(artifact_path.read_text())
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
        results.append(score)
        outputs.append({
            "task_id": rec["task_id"], "difficulty": rec["difficulty"],
            "parsed": score["parsed"] == 1.0,
            "n_pred": len(pred_forge.exceptions) if pred_forge else 0,
            "n_exp": len(expected.exceptions),
        })
        if (i + 1) % 50 == 0:
            print(f"[eval] {i+1}/{len(recs)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    if opts.resume and artifact_path.exists():
        old = json.loads(artifact_path.read_text())
        all_results = old.get("results_accum", []) + results
        all_outputs = old.get("per_prediction", []) + outputs
    else:
        all_results, all_outputs = results, outputs
    summary = summarize(all_results)
    artifact = {
        "run": opts.run, "base_model": opts.base_model, "adapter": opts.adapter,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n": len(all_outputs), "metrics": summary,
        "per_prediction": all_outputs, "results_accum": all_results,
    }
    out_dir = Path(opts.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")

    print("=" * 60)
    print(f"run={opts.run} n={len(recs)} adapter={opts.adapter}")
    for k, v in summary.items():
        print(f"  {k:28s} {v:.4f}" if isinstance(v, float) else f"  {k:28s} {v}")
    print(f"artifact -> {artifact_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
