"""Modal training app (primary cloud). QLoRA SFT on Qwen/Qwen3.8-27B.

Pay apps are scanned PDFs, so the model is multimodal-native: we train with a
Qwen3-VL AutoProcessor (image + text), never text-only. Always 4-bit QLoRA
(QLORA_BITS=4) — the L4 (24GB) cannot hold the 28B VL model in bf16, so even
--smoke runs quantized (the point is to validate the DeltaNet tooling on 4-bit).

Run:
  modal run cloud/modal_train.py --smoke
  modal run cloud/modal_train.py --epochs 3 --data forge/data/train.jsonl
  modal run cloud/modal_train.py --resume /checkpoints/sft/checkpoint-100
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

_CLOUD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CLOUD_DIR.parent

# Config lives in plumb_model.config (sibling workstream). Until it lands,
# fall back to documented env vars (see .env.example).
BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.8-27B")
BASE_MODEL_FALLBACK = os.environ.get(
    "BASE_MODEL_FALLBACK", "Qwen/Qwen3.8-27B-FP8")

# Qwen/Qwen3.8-27B is Apache-2.0 (not gated), so HF_TOKEN is optional. Modal
# Secret.from_name raises lazily at deploy time (not at call time), so a
# try/except around it can't swallow it; use an env-var fallback instead.
_HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})

app = modal.App("plumb-train")
vol = modal.Volume.from_name("plumb-checkpoints", create_if_missing=True)

_IGNORE = [".venv", "data", "*.egg-info", "__pycache__", ".pytest_cache"]
image = (
    modal.Image.from_dockerfile(str(_CLOUD_DIR / "Dockerfile"))
    .add_local_dir(_REPO_ROOT / "model", remote_path="/workspace/model",
                   copy=True, ignore=_IGNORE)
    .add_local_dir(_REPO_ROOT / "forge", remote_path="/workspace/forge",
                   copy=True, ignore=_IGNORE)
)
GPU = os.environ.get("PLUMB_GPU", "A100")  # A100 40GB: L4 24GB OOMs on the 28B VL smoke (2026-08-19 gate)


def _synthetic_task() -> dict:
    import random

    from plumb_forge.generate import task as gen_task
    t = gen_task(random.Random(0), seed=0, n_exceptions=0)
    return t.model_dump()


@app.function(image=image, gpu=GPU, volumes={"/checkpoints": vol},
              secrets=[HF_SECRET], timeout=60 * 60 * 6)
def train(data: bytes, smoke: bool = False, epochs: int = 2,
          resume_from_checkpoint: str = "", out: str = "/checkpoints/sft") -> str:
    """QLoRA SFT. load_in_4bit is always True (QLORA_BITS=4, L4 24GB).

    Delegates to plumb_model.train.train (single training code path shared
    with `python -m plumb_model.train`). The raw task JSONL is written to a
    temp file; real records are built by the shared pipeline.
    """
    import json
    import tempfile
    from pathlib import Path

    if not os.environ.get("HF_TOKEN"):
        print("WARN: HF_TOKEN not set (Modal Secret 'huggingface-secret' "
              "absent). Gated models will fail to load.")

    tasks = []
    if data:
        for line in data.decode("utf-8").splitlines():
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    if not tasks:
        print("WARN: no tasks in payload — falling back to synthetic records")
        tasks = [_synthetic_task()]

    from plumb_model.train import train as sft

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
        tmp = Path(f.name)
    try:
        result = sft(smoke=smoke, epochs=epochs, data=str(tmp),
                     out=out, resume=resume_from_checkpoint,
                     max_tasks=(2 if smoke else None))
    finally:
        tmp.unlink(missing_ok=True)

    vol.commit()
    return result


@app.local_entrypoint()
def main(smoke: bool = False, epochs: int = 2,
         data: str = "forge/data/train.jsonl", resume: str = "",
         out: str = "/checkpoints/sft") -> None:
    """Forward local CLI args to train.remote(...)."""
    path = Path(data)
    blob = path.read_bytes() if path.exists() else b""
    if not blob:
        print(f"WARN: {data} not found (it is gitignored) — "
              "falling back to synthetic records")
    print(f"launching train(smoke={smoke}, epochs={epochs}, data={data}, out={out})")
    train.remote(blob, smoke=smoke, epochs=epochs,
                 resume_from_checkpoint=resume, out=out)
