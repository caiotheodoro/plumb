#!/usr/bin/env python3
"""Training-split transport/resource smoke for v0.6, never a benchmark output.

Runs at most a few frozen train-split prompts to verify endpoint operation,
image acceptance, parse-shape transport, memory/throughput and context use.
The output is not used to tune prompts, tasks or decoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "forge" / "scripts"))

from plumb_forge.v06_generate import generate_v06_tasks  # noqa: E402
from plumb_forge.v06_spec import TRAIN_QUADRUPLE  # noqa: E402
from v06_infer import proc_cpu_seconds, proc_memory_bytes, request_one  # noqa: E402


def working_tree_hash() -> str:
    files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    h = hashlib.sha256()
    for name in sorted(files):
        p = ROOT / name
        if p.is_file():
            h.update(name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def provenance(schema: str) -> dict:
    return {
        "schema": schema,
        "protocol_version": "v06-scan-r1",
        "benchmark_version": "0.6",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_tree_sha256": working_tree_hash(),
        "deviations": [],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "v06" / "transport_smoke.json")
    ap.add_argument("--server-pid", type=int, default=None)
    args = ap.parse_args()
    tasks, metas, rendered = generate_v06_tasks(*TRAIN_QUADRUPLE, n=args.n, partition="train", legibility=True)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for i, (t, r) in enumerate(zip(tasks, rendered)):
            paths = []
            for k, png in enumerate(r.pngs, 1):
                p = Path(td) / f"{i}-{k}.png"
                p.write_bytes(png)
                paths.append(p)
            wall0 = time.time()
            cpu0 = time.process_time()
            server_cpu0 = proc_cpu_seconds(args.server_pid)
            try:
                resp, payload = request_one(args.endpoint, paths)
                choice = (resp.get("choices") or [{}])[0]
                rows.append({"task_id": t.task_id, "transport_ok": True,
                             "usage": resp.get("usage"), "finish_reason": choice.get("finish_reason"),
                             "completion_chars": len(choice.get("message", {}).get("content", "")),
                             "wall_seconds": time.time() - wall0,
                             "cpu_seconds_client": time.process_time() - cpu0,
                             "payload_bytes": len(payload),
                             "server_cpu_seconds": None if server_cpu0 is None or proc_cpu_seconds(args.server_pid) is None else proc_cpu_seconds(args.server_pid) - server_cpu0,
                             "server_memory_after": proc_memory_bytes(args.server_pid)})
            except Exception as e:
                rows.append({"task_id": t.task_id, "transport_ok": False, "error": repr(e),
                             "wall_seconds": time.time() - wall0,
                             "cpu_seconds_client": time.process_time() - cpu0})
    ok = all(r.get("transport_ok") for r in rows)
    total_wall = sum(r["wall_seconds"] for r in rows)
    cpu_sum = sum(r.get("server_cpu_seconds") or 0.0 for r in rows)
    projected_cpu_hours_400 = (400.0 / max(1, len(rows))) * cpu_sum / 3600.0 if cpu_sum else None
    # Server CPU is not visible here; the inference runner measures process
    # CPU externally for the registered lane. This smoke records transport
    # wall and client CPU only.
    obj = provenance("plumb.v06_transport_smoke/1")
    obj.update({"n": args.n, "transport_ok": ok,
                "rows": rows, "total_wall_seconds": total_wall,
                "no_benchmark_outputs_read": True,
                "projected_cpu_hours_400": projected_cpu_hours_400})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    print(json.dumps(obj, indent=2, sort_keys=True))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
