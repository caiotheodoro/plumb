#!/usr/bin/env python3
"""Generate raw completions for a prompts file with a local GGUF model.

Standard library plus `llama_cpp` only. This process never imports the
benchmark code and never sees a task file: its only input is the prompts
file written by `lm_zero_shot.py prepare`, which carries no gold. Run it
with an interpreter that has llama-cpp-python, e.g.

  LLM_PY=/path/venv/bin/python make lm-generate GGUF=/path/model.gguf

One JSON line per prompt is appended and flushed, in the order of the
prompts file; a rerun resumes and refuses rows written under another model
file, prompt or decoding setting. A prompt shared by both benchmark versions
(the task is identical in v0.2 and v0.3) is answered once: decoding is
greedy, so a second call would return the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

RECORD_SCHEMA = "plumb.run_record/1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def utc(t: float) -> str:
    """Unix time as an ISO-8601 UTC timestamp, second resolution."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--model-id", required=True,
                    help="public identifier, e.g. hub repo@revision:file")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stop-at", type=float, default=None,
                    help="unix time after which no new prompt is started")
    o = ap.parse_args()

    import llama_cpp
    gguf = Path(o.gguf)
    model_sha = sha256_file(gguf)
    decoding = {"temperature": 0.0, "top_p": 1.0, "top_k": 1,
                "repeat_penalty": 1.0, "max_tokens": o.max_tokens,
                "seed": o.seed, "n_ctx": o.n_ctx}
    run = {"model_id": o.model_id, "model_file_sha256": model_sha,
           "model_file_bytes": gguf.stat().st_size, "decoding": decoding,
           "runtime": f"llama-cpp-python {llama_cpp.__version__}",
           "threads": o.threads, "cpu": cpu_model(), "gpu": None}
    prompts = [json.loads(ln) for ln in Path(o.prompts).read_text().splitlines()
               if ln.strip()]
    if o.limit:
        prompts = prompts[:o.limit]
    out = Path(o.out)
    done = set()
    if out.exists():
        want = {p["prompt_sha256"]: p["task_id"] for p in prompts}
        for n, line in enumerate(out.read_text().splitlines(), 1):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                sys.exit(f"{out}:{n}: malformed line; refusing to resume")
            if (r["model_file_sha256"] != model_sha
                    or r["decoding"] != decoding
                    or want.get(r["prompt_sha256"]) != r["task_id"]):
                sys.exit(f"{out}:{n}: row from another model, prompt or "
                         "decoding setting; start a new output file")
            done.add(r["prompt_sha256"])
    llm = llama_cpp.Llama(model_path=str(gguf), n_ctx=o.n_ctx,
                          n_threads=o.threads, n_threads_batch=o.threads,
                          seed=o.seed, verbose=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as fh:
        for p in prompts:
            if p["prompt_sha256"] in done:
                continue
            if o.stop_at is not None and time.time() >= o.stop_at:
                break
            c0, t0 = cpu_seconds(), time.time()
            started = utc(t0)
            resp = llm.create_chat_completion(
                messages=p["messages"], temperature=0.0, top_p=1.0, top_k=1,
                repeat_penalty=1.0, max_tokens=o.max_tokens, seed=o.seed)
            ch = resp["choices"][0]
            row = {"schema": RECORD_SCHEMA, "task_id": p["task_id"],
                   "benchmark_versions": p["benchmark_versions"],
                   "task_signatures": p["task_signatures"],
                   "prompt_version": p["prompt_version"],
                   "prompt_sha256": p["prompt_sha256"],
                   "raw_completion": ch["message"]["content"],
                   "finish_reason": ch["finish_reason"],
                   "prompt_tokens": resp["usage"]["prompt_tokens"],
                   "completion_tokens": resp["usage"]["completion_tokens"],
                   "wall_s": round(time.time() - t0, 3),
                   "cpu_s": round(cpu_seconds() - c0, 3),
                   "started_at_utc": started,
                   "finished_at_utc": utc(time.time()),
                   **run}
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
