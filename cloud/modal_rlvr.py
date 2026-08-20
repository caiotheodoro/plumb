"""Modal GRPO RLVR trainer (P4) — stub-but-structured.

Per docs/methodology.md §3.2: GRPO with the Dr.GRPO fix (drop per-token
length normalization), DAPO-style decoupled clip (high 1.0 / low 0.2),
dynamic sampling of non-saturated prompts, G≈8–16, outcome-verifier-as-oracle
only (no PRM — narrow, machine-verifiable output, safest against reward
hacking).

The reward wraps the forge oracle (plumb_forge.verify/score) — lazy-imported
so this module imports cleanly without forge installed. The trainer body is a
TODO (RLVR is P4, after the SFT smoke gate), but the shape, reward wiring, and
config plumbing are real and documented.

Run:
  modal run cloud/modal_rlvr.py --prompts forge/data/rlvr-prompts.jsonl --iters 200
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

_CLOUD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CLOUD_DIR.parent

# Qwen/Qwen3.8-27B is Apache-2.0 (not gated); HF_TOKEN optional. from_name
# raises lazily at deploy time, so use an env-var fallback instead.
_HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})

app = modal.App("plumb-rlvr")
vol = modal.Volume.from_name("plumb-checkpoints", create_if_missing=True)

_IGNORE = [".venv", "data", "*.egg-info", "__pycache__", ".pytest_cache"]
image = (
    modal.Image.from_dockerfile(str(_CLOUD_DIR / "Dockerfile"))
    .add_local_dir(_REPO_ROOT / "model", remote_path="/workspace/model",
                   copy=True, ignore=_IGNORE)
    .add_local_dir(_REPO_ROOT / "forge", remote_path="/workspace/forge",
                   copy=True, ignore=_IGNORE)
)
GPU = "L4"

# GRPO hyperparameters (methodology §3.2)
GRPO_G = int(os.environ.get("GRPO_G", "8"))          # rollouts per prompt, 8-16
DAPO_CLIP_HIGH = float(os.environ.get("DAPO_CLIP_HIGH", "1.0"))
DAPO_CLIP_LOW = float(os.environ.get("DAPO_CLIP_LOW", "0.2"))
DR_GRPO_LEN_NORM = False                             # drop per-token length norm


def reward(answer: str, expected: dict) -> float:
    """Outcome reward: forge oracle severity-weighted recall minus FP penalty.

    CONTRACTS.md §2: score_predictions returns {caught, total, fp, parsed}.
    Reward = caught/total scaled, minus a false-positive penalty — dense and
    deterministic (no LLM judge, no PRM). Free-string model output is bridged
    to forge enums via plumb_model.benchmark_eval.to_forge_verdict, so drift
    never silently corrupts the reward.
    """
    from plumb_forge.schema import Verdict
    from plumb_forge.score import score_predictions
    from plumb_model.schema import parse  # model output parser (camelCase)
    from plumb_model.benchmark_eval import to_forge_verdict

    predicted = parse(answer)
    if predicted is None:
        return -1.0  # unparsed answer: hard penalty
    expected_v = Verdict.model_validate(expected)
    pred_v = to_forge_verdict(predicted)
    if pred_v is None:
        return -1.0
    s = score_predictions(expected_v, pred_v)
    recall = s["caught"] / s["total"] if s["total"] else 1.0
    return recall - 0.5 * s["fp"]  # false-positive penalty


@app.function(image=image, gpu=GPU, volumes={"/checkpoints": vol},
              secrets=[HF_SECRET], timeout=60 * 60 * 12)
def rlvr(prompts: bytes, base_adapter: str = "/checkpoints/sft/final",
         iters: int = 200, group_size: int = GRPO_G) -> str:
    # TODO(P4): GRPO + Dr.GRPO (no per-token length normalization), DAPO
    # decoupled clip (high=1.0 / low=0.2), dynamic sampling of non-saturated
    # prompts. Rollouts G=group_size per prompt against the base adapter,
    # verifier-filter (reward() above), advantage update, save to volume.
    raise NotImplementedError(
        "P4: GRPO RLVR against the forge oracle — reward() is wired, "
        "trainer body pending the SFT smoke gate")
    return "done"


@app.local_entrypoint()
def main(prompts: str = "forge/data/rlvr-prompts.jsonl",
         iters: int = 200) -> None:
    blob = Path(prompts).read_bytes() if Path(prompts).exists() else b""
    rlvr.remote(blob, iters=iters)
