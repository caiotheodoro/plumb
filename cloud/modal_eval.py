"""Modal eval: score the trained Plumb adapter against the held-out benchmark.

Runs on L4 (24GB) — Qwen2.5-VL-7B bf16 + LoRA fits. Extract-then-verify:
the model transcribes printed fields; the forge oracle scores.

Run:
  modal run cloud/modal_eval.py --adapter /checkpoints/sft-r1-final \
      --tasks forge/data/benchmark.jsonl --out /checkpoints/eval-results.jsonl \
      --max-tasks 100
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

_CLOUD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CLOUD_DIR.parent

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
_HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})

app = modal.App("plumb-eval")
vol = modal.Volume.from_name("plumb-checkpoints", create_if_missing=True)

_IGNORE = [".venv", "data", "*.egg-info", "__pycache__", ".pytest_cache"]
image = (
    modal.Image.from_dockerfile(str(_CLOUD_DIR / "Dockerfile"))
    .add_local_dir(_REPO_ROOT / "model", remote_path="/workspace/model",
                   copy=True, ignore=_IGNORE)
    .add_local_dir(_REPO_ROOT / "forge", remote_path="/workspace/forge",
                   copy=True, ignore=_IGNORE)
)


@app.function(image=image, gpu="L4", volumes={"/checkpoints": vol},
              secrets=[HF_SECRET], timeout=60 * 60 * 2)
def evaluate(tasks_bytes: bytes, adapter: str, out: str, max_tasks: int = 0) -> dict:
    """Load the adapter and score up to max_tasks (0 = all) benchmark tasks.

    `out` defaults to /checkpoints/eval-results.jsonl (on the mounted Volume)
    so progress can be polled via `modal volume ls`.
    """
    from pathlib import Path

    from plumb_model.benchmark_eval import LocalHFProvider, run_benchmark

    src = Path("/tmp/eval_tasks.jsonl")
    src.write_bytes(tasks_bytes)
    if max_tasks and max_tasks > 0:
        lines = src.read_text().splitlines()
        tmp = Path("/tmp/bench_subset.jsonl")
        tmp.write_text("\n".join(lines[:max_tasks]) + "\n")
        tasks_file = str(tmp)
    else:
        tasks_file = str(src)

    provider = LocalHFProvider(model_name=BASE_MODEL, adapter_path=adapter,
                               mode="extract")
    provider._load()
    run_benchmark(
        Path(tasks_file), "local", concurrency=1, out=Path(out),
        adapter_path=adapter, provider=provider, mode="extract",
    )
    vol.commit()
    return {"tasks_file": tasks_file, "adapter": adapter, "out": out}


@app.local_entrypoint()
def main(adapter: str = "/checkpoints/sft-extract/final",
         tasks: str = "forge/data/benchmark.jsonl",
         out: str = "/checkpoints/eval-results.jsonl", max_tasks: int = 100) -> None:
    tasks_path = Path(tasks)
    if not tasks_path.exists() and not tasks_path.is_absolute():
        tasks_path = _REPO_ROOT / tasks_path
    blob = tasks_path.read_bytes() if tasks_path.exists() else b""
    if not blob:
        print(f"WARN: {tasks_path} not found — upload a subset yourself or check path")
    print(f"launching eval(adapter={adapter}, tasks={tasks_path}, max_tasks={max_tasks})")
    evaluate.remote(blob, adapter, out, max_tasks)
