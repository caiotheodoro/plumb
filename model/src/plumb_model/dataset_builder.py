"""Multimodal SFT dataset builder: forge Task JSONL -> sharded jsonl.

Forge hashes-and-discards the rendered PNG (Task.image_payapp_sha256). This
builder re-renders each pay app via plumb_forge.generate.render_app and
asserts the sha256 matches, so training sees real pixels, not a hash. Records
carry the base64 PNG plus system/user text and the oracle verdict converted to
the model output contract (camelCase) so SFT targets match eval parse().

plumb_forge must be importable (pytest sets ../forge/src via pyproject;
otherwise PYTHONPATH=src:../forge/src).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import random
from pathlib import Path

from .config import get_config
from .extract import EXTRACT_PROMPT, extract_image_png
from .schema import SYSTEM_PROMPT, ExceptionOut, VerdictOut

_log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASKS_FILE = _REPO_ROOT / "forge" / "data" / "train.jsonl"
SMOKE_N = 8

USER_PROMPT = (
    "Review the attached G702/G703 pay application image. Recompute every "
    "line's arithmetic and tie the G702 summary to the G703 schedule of "
    "values, retainage, prior payments, change orders, and waivers. "
    "Emit only the verdict JSON."
)


def _b64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode()


def convert_verdict(verdict) -> dict:
    """forge Verdict -> model output contract (camelCase VerdictOut)."""
    return VerdictOut(
        verdict=verdict.verdict,
        exceptions=[
            ExceptionOut(
                type=e.type.value,
                severity=e.severity.value,
                line=e.line,
                observed=e.observed,
                corrected=e.corrected,
                citation=e.citation,
                correction=e.correction,
            )
            for e in verdict.exceptions
        ],
    ).model_dump()


def _assistant_json(task, target: str) -> str:
    if target == "extract":
        return json.dumps(task.payapp.model_dump(mode="json"),
                          separators=(",", ":"))
    return json.dumps(convert_verdict(task.expected), separators=(",", ":"))


def build_record(task, target: str = "extract",
                 render: str = "") -> dict | None:
    """Render the pay app image, verify the sha256, return an SFT record.

    `target` is "extract" (printed PayApplication JSON) or "verdict"
    (oracle exception report). None if the re-rendered bytes don't hash
    to Task.image_payapp_sha256 (mismatch is logged and the task skipped).
    """
    from plumb_forge.generate import _raw_pixels, render_app

    if target not in ("extract", "verdict"):
        raise ValueError(f"unknown target {target!r}")
    img = render_app(task.payapp, task.context)
    sha = hashlib.sha256(_raw_pixels(img)).hexdigest()
    if sha != task.image_payapp_sha256:
        _log.warning("sha256 mismatch for %s: got %s want %s",
                     task.task_id, sha, task.image_payapp_sha256)
        return None
    # Official scan stays the identity check. By default the extractor
    # trains on a large-type view — 14px + blur on 760x900 is why 768px SFT
    # stalled. `render="official"` trains on the scan itself, which is what
    # deployment actually sees; the view-trained adapter drops to 0.852 field
    # accuracy there (Round 3).
    if target == "extract" and (render or "view") == "view":
        img = extract_image_png(task.payapp, task.context)
    user_text = EXTRACT_PROMPT if target == "extract" else USER_PROMPT
    return {
        "task_id": task.task_id,
        "image_b64": _b64(img),
        "user_text": user_text,
        "system": SYSTEM_PROMPT if target == "verdict" else EXTRACT_PROMPT,
        "assistant_json": _assistant_json(task, target),
    }


def build(tasks_jsonl: Path, out_dir: Path, split: str = "train",
          val_fraction: float = 0.1, max_tasks: int | None = None,
          smoke: bool = False, seed: int | None = None,
          target: str = "extract", render: str = "") -> dict:
    """Convert forge task JSONL into sharded jsonl with a train/val split.

    Returns stats: {"wrote", "shards", "sha_checked", "sha_mismatch"}.
    """
    from plumb_forge.schema import Task

    cfg = get_config()
    seed = cfg.seed_train if seed is None else seed
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [ln for ln in tasks_jsonl.read_text().splitlines() if ln.strip()]
    if max_tasks is not None:
        lines = lines[:max_tasks]
    rng = random.Random(seed)
    rng.shuffle(lines)
    if split == "benchmark":
        selected = [ln for ln in lines
                    if Task.model_validate_json(ln).partition == "benchmark"]
        if not selected and lines:
            _log.warning("no benchmark-partitioned tasks in %s; using all lines",
                         tasks_jsonl)
            selected = lines
        n_val = 0
    else:
        n_val = 0 if split == "all" else max(1, round(len(lines) * val_fraction))
        if split == "train":
            selected = lines[:-n_val] if n_val else lines
        elif split == "val":
            selected = lines[-n_val:] if n_val else []
        else:
            selected = lines

    stats = {"wrote": 0, "shards": 0, "sha_checked": 0, "sha_mismatch": 0}
    shard: list[dict] = []
    shard_size = 256
    shard_i = 0
    for line in selected:
        task = Task.model_validate_json(line)
        rec = build_record(task, target=target, render=render)
        stats["sha_checked"] += 1
        if rec is None:
            stats["sha_mismatch"] += 1
            continue
        shard.append(rec)
        if len(shard) >= shard_size:
            _write_shard(out_dir, split, shard_i, shard)
            stats["wrote"] += len(shard)
            stats["shards"] += 1
            shard_i += 1
            shard = []
    if shard:
        _write_shard(out_dir, split, shard_i, shard)
        stats["wrote"] += len(shard)
        stats["shards"] += 1
    return stats


def _write_shard(out_dir: Path, split: str, shard_i: int, rows: list[dict]) -> None:
    out = out_dir / f"{split}-shard-{shard_i:04d}.jsonl"
    with open(out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    _log.info("wrote %s (%d examples)", out, len(rows))


def smoke(tasks_file: Path = DEFAULT_TASKS_FILE, out_dir: Path | None = None,
          n: int = SMOKE_N) -> dict:
    """Build a tiny dataset (default 8 tasks) for CI/smoke runs."""
    out_dir = Path("/tmp/plumb_model_smoke") if out_dir is None else out_dir
    return build(tasks_file, out_dir, split="all", max_tasks=n)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build multimodal SFT dataset from forge JSONL")
    ap.add_argument("--tasks-file", default=str(DEFAULT_TASKS_FILE))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", choices=["train", "val", "all", "benchmark"], default="train")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--target", choices=["extract", "verdict"], default="extract")
    ap.add_argument("--render", choices=["view", "official"], default="view",
                    help="image to train on for --target extract")
    args = ap.parse_args()
    tasks_file = Path(args.tasks_file)
    out_dir = Path(args.out_dir)
    stats = smoke(tasks_file, out_dir) if args.smoke else build(
        tasks_file, out_dir, split=args.split, val_fraction=args.val_fraction,
        max_tasks=args.max_tasks, seed=args.seed, target=args.target,
        render=args.render)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
