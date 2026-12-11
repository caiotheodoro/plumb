#!/usr/bin/env python3
"""Greedy CUDA evaluation for the frozen v0.7 text recipe.

The implementation parses forge Task JSONL files, renders the exact canonical
text prompt, generates greedily (300 new tokens), parses without repair, and
writes (1) the v0.7 rows object and (2) one verbatim raw-completion JSONL.
Heavy ML imports are local so validation never downloads weights or performs
inference; only the authorized AWS post-freeze lane executes `evaluate`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from plumb_curriculum.textdata import SYSTEM_PROMPT_TEXT, render_text

EVAL_RECIPE = {
    "decoding": "greedy",
    "max_new_tokens": 300,
    "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT_TEXT.encode()).hexdigest(),
    "raw_output_handling": "raw completion verbatim per task in a sidecar JSONL; parsed rows contain no repaired output",
}
ROWS_SCHEMA = "plumb.v07_rows/1"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_ids_sha256(tasks) -> str:
    return hashlib.sha256("\n".join(t.task_id for t in tasks).encode()).hexdigest()


def load_forge_tasks(paths: list[str]) -> list:
    from plumb_forge.schema import Task
    tasks = []
    for name in paths:
        path = Path(name)
        if not path.exists():
            raise FileNotFoundError(path)
        rows = [Task.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"{path}: empty evaluation file")
        tasks.extend(rows)
    ids = [t.task_id for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task ids across evaluation files")
    versions = {getattr(t, "benchmark_version", None) for t in tasks}
    if versions != {"0.7"}:
        raise ValueError(f"evaluation files must all be benchmark_version 0.7, got {sorted(versions)}")
    return tasks


def parsed_exception_spec(verdict) -> list[list[str]] | None:
    if verdict is None:
        return None
    return [[e.type.value, e.severity.value, e.line] for e in verdict.exceptions]


def authenticate_eval_files(paths: list[str], seeds_file: str | None) -> list[dict[str, Any]]:
    """Authenticate exact post-freeze evaluation inputs before inference."""
    if not seeds_file:
        raise ValueError("--seeds-file is required so evaluation inputs are authenticated post-freeze artifacts")
    spath = Path(seeds_file)
    seed_obj = json.loads(spath.read_text())
    files = seed_obj.get("files", {})
    canonical = [f"eval-{i}.jsonl" for i in range(5)]
    if [Path(p).name for p in paths] != canonical:
        raise ValueError("evaluation inputs must be exactly eval-0.jsonl through eval-4.jsonl in canonical order")
    records = []
    for name, raw in zip(canonical, paths, strict=True):
        path = Path(raw)
        got = {"sha256": _sha256_file(path), "n": sum(1 for line in path.read_text().splitlines() if line.strip())}
        want = files.get(name, {})
        if got["sha256"] != want.get("sha256") or got["n"] != want.get("n"):
            raise ValueError(f"{path} is not the authenticated post-freeze {name} recorded in the seeds artifact")
        records.append({"path": str(path), **got})
    return records


def evaluate(opts: argparse.Namespace) -> dict[str, Any]:
    """Run greedy inference and write rows plus verbatim completions."""
    import torch
    from peft import PeftModel
    from plumb_forge.schema import Verdict
    from plumb_forge.score import score_predictions, summarize
    from plumb_model.benchmark_eval import to_forge_verdict
    from plumb_model.schema import parse as parse_verdict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the v0.7 eval recipe runs only on the authorized AWS GPU host")
    eval_file_records = authenticate_eval_files(list(opts.eval_file), getattr(opts, "seeds_file", None))
    tasks = load_forge_tasks(list(opts.eval_file))
    tokenizer = AutoTokenizer.from_pretrained(opts.base_repo, revision=opts.base_revision, trust_remote_code=True)
    for attr in ("has_thinking", "enable_thinking"):
        if hasattr(tokenizer, attr):
            setattr(tokenizer, attr, False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        opts.base_repo, revision=opts.base_revision, dtype=torch.bfloat16, trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, opts.adapter)
    model.cuda().eval()

    raw_path = Path(opts.raw_out) if opts.raw_out else Path(opts.out).parent / f"{opts.arm}-seed{opts.seed}.raw.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    pred_specs: list[Any] = []
    score_rows: list[dict[str, float]] = []
    t0 = time.perf_counter()
    with raw_path.open("w") as rawf:
        for i, task in enumerate(tasks):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_TEXT},
                {"role": "user", "content": render_text(task)},
            ]
            try:
                ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_tensors="pt",
                )
            except TypeError:
                ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
                )
            ids = ids.to(model.device)
            with torch.no_grad():
                out_ids = model.generate(
                    input_ids=ids,
                    max_new_tokens=opts.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                )
            completion = tokenizer.decode(out_ids[0, ids.shape[-1]:], skip_special_tokens=False)
            rawf.write(json.dumps({"task_id": task.task_id, "raw_completion": completion}, separators=(",", ":")) + "\n")
            parsed = to_forge_verdict(parse_verdict(completion))
            pred_specs.append(parsed_exception_spec(parsed))
            expected = Verdict.model_validate(task.expected.model_dump(mode="json"))
            score_rows.append(score_predictions(expected, parsed))
            if (i + 1) % 50 == 0:
                print(f"[eval] {i + 1}/{len(tasks)}", flush=True)
    wall = time.perf_counter() - t0
    metrics = summarize(score_rows)
    rows_obj = {
        "schema": ROWS_SCHEMA,
        "arm": opts.arm,
        "seed": opts.seed,
        "benchmark_version": "0.7",
        "task_ids_sha256": task_ids_sha256(tasks),
        "pred": pred_specs,
        "eval_files": eval_file_records,
        "raw_completions_file": raw_path.name,
        "raw_completions_sha256": _sha256_file(raw_path),
        "metrics_at_generation_time": {k: v for k, v in metrics.items()},
        "effort": {
            "wall_seconds": round(wall, 3),
            "tasks_per_second": len(tasks) / wall if wall else None,
            "cuda_max_memory_bytes": int(torch.cuda.max_memory_allocated()),
        },
        "recipe": dict(EVAL_RECIPE),
        "base_repo": opts.base_repo,
        "base_revision": opts.base_revision,
        "adapter": opts.adapter,
    }
    out = Path(opts.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows_obj, indent=2, sort_keys=True) + "\n")
    return rows_obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-repo", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--base-revision")
    ap.add_argument("--adapter")
    ap.add_argument("--eval-file", nargs="+",
                    help="exactly eval-0.jsonl through eval-4.jsonl in canonical order")
    ap.add_argument("--seeds-file", help="authenticated post-freeze v0.7 seeds/data digest artifact")
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out")
    ap.add_argument("--raw-out")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--print-config", action="store_true")
    o = ap.parse_args()
    if o.print_config:
        print(json.dumps(EVAL_RECIPE, indent=2, sort_keys=True))
        return 0
    missing = [
        name for name, value in {
            "base-revision": o.base_revision, "adapter": o.adapter, "eval-file": o.eval_file,
            "arm": o.arm, "seed": o.seed, "out": o.out, "seeds-file": o.seeds_file,
        }.items() if value in (None, "", [])
    ]
    if missing:
        ap.error("refusing evaluation without explicit pinned arguments: " + ", ".join(missing))
    evaluate(o)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
