#!/usr/bin/env python3
"""Sequential local inference runner for the frozen v0.6 scan lane.

This script performs no scoring and reads no gold labels. It writes raw
run_record rows only. Server startup is external so binary hash/flags can be
recorded independently.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
from plumb_forge.v06_spec import DECODING, MODEL, PROMPT, RUNTIME  # noqa: E402


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def request_one(endpoint: str, images: list[Path], timeout: int = 1800) -> tuple[dict, str]:
    content = [{"type": "text", "text": PROMPT}]
    for p in images:
        content.append({"type": "image_url", "image_url": {"url": image_data_url(p)}})
    payload = {
        "model": "qwen2.5-vl-3b-instruct",
        "messages": [{"role": "user", "content": content}],
        "temperature": DECODING["temperature"],
        "top_k": DECODING["top_k"],
        "top_p": DECODING["top_p"],
        "repeat_penalty": DECODING["repeat_penalty"],
        "seed": DECODING["seed"],
        "max_tokens": DECODING["max_tokens"],
    }
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode()), json.dumps(payload, sort_keys=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=Path, required=True, help="model frame JSONL with task_id,seed,image_paths")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--endpoint", default=RUNTIME["endpoint"])
    ap.add_argument("--server-binary", type=Path, required=True)
    ap.add_argument("--model-file", type=Path, required=True)
    ap.add_argument("--mmproj-file", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start-index", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(x) for x in args.frame.read_text().splitlines() if x.strip()]
    rows = rows[args.start_index:]
    if args.limit is not None:
        rows = rows[:args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model_sha = sha_file(args.model_file)
    mmproj_sha = sha_file(args.mmproj_file)
    bin_sha = sha_file(args.server_binary)
    expected = {x["name"]: x for x in MODEL["files"]}
    hash_check = {
        args.model_file.name: {"sha256": model_sha, "expected": expected[args.model_file.name]["sha256"],
                                "match": model_sha == expected[args.model_file.name]["sha256"]},
        args.mmproj_file.name: {"sha256": mmproj_sha, "expected": expected[args.mmproj_file.name]["sha256"],
                                 "match": mmproj_sha == expected[args.mmproj_file.name]["sha256"]},
    }
    if not all(x["match"] for x in hash_check.values()):
        raise SystemExit("pinned model artifact hash mismatch: " + json.dumps(hash_check))

    with args.out.open("a") as out:
        for index, row in enumerate(rows, start=args.start_index):
            rec = {
                "schema": "plumb.run_record/2",
                "protocol_version": "v06-scan-r1",
                "benchmark_version": "0.6",
                "task_id": row["task_id"],
                "generation_seed": row["seed"],
                "draw_index": index,
                "image_sha256": row["image_sha256"],
                "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                "message_template_sha256": hashlib.sha256(b"v06-openai-chat-images-v1").hexdigest(),
                "model": {"id": MODEL["id"], "revision": MODEL["revision"],
                          "file_sha256": model_sha, "mmproj_sha256": mmproj_sha,
                          "file_bytes": args.model_file.stat().st_size,
                          "mmproj_bytes": args.mmproj_file.stat().st_size},
                "endpoint": args.endpoint,
                "server_binary_sha256": bin_sha,
                "decoding": DECODING,
                "runtime": {"pid": os.getpid(), "platform": sys.platform,
                            "threads": 4, "server_commit": RUNTIME["commit"]},
                "transport_errors": [],
                "retry_count": 0,
                "started_at_utc": utcnow(),
            }
            cpu0 = time.process_time()
            wall0 = time.time()
            response = None
            for attempt in range(3):
                try:
                    response, payload_json = request_one(args.endpoint, [Path(p) for p in row["image_paths"]])
                    rec["request_payload_sha256"] = hashlib.sha256(payload_json.encode()).hexdigest()
                    break
                except Exception as e:  # transport failure is a row, never deletion
                    rec["transport_errors"].append({"attempt": attempt + 1, "error": repr(e), "at_utc": utcnow()})
                    rec["retry_count"] = attempt + 1
                    time.sleep(2)
            rec["finished_at_utc"] = utcnow()
            rec["wall_seconds"] = time.time() - wall0
            rec["cpu_seconds"] = time.process_time() - cpu0
            if response is None:
                rec["raw_completion"] = ""
                rec["transport_failed"] = True
                rec["usage"] = None
            else:
                choice = (response.get("choices") or [{}])[0]
                rec["raw_completion"] = choice.get("message", {}).get("content", "")
                rec["transport_failed"] = False
                rec["usage"] = response.get("usage")
                rec["finish_reason"] = choice.get("finish_reason")
            out.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
            out.flush()
            print(json.dumps({"index": index, "task_id": row["task_id"], "wall_seconds": rec["wall_seconds"], "failed": rec["transport_failed"]}), flush=True)


if __name__ == "__main__":
    main()
