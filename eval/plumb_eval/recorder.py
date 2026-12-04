"""Run records for language-model rows: what was asked, what came back.

One record per prompt (`plumb.run_record/1`). A record binds a raw
completion to the sha256 of the exact prompt, the benchmark version(s) and
task signature(s) the prompt was rendered from, the model file digest, the
decoding settings, the runtime, and the observed cost of the call. Scores
are never stored in a record: they are recomputed from `raw_completion` by
code, every time (`eval/scripts/lm_zero_shot.py aggregate`).

Loading is strict. A malformed line, a missing key, a duplicate prompt, a
record whose prompt digest does not match the prompt rebuilt from the task
file, or a record from two different model files in one run each raise
`RecordError`; nothing is skipped silently.
"""

from __future__ import annotations

import json
from pathlib import Path

from plumb_forge.schema import ExceptionType, Exception_, Severity, Task, Verdict
from plumb_forge.version import task_version

from . import textpayload

RECORD_SCHEMA = "plumb.run_record/1"
REQUIRED = (
    "schema", "task_id", "benchmark_versions", "task_signatures",
    "prompt_version", "prompt_sha256", "raw_completion", "finish_reason",
    "prompt_tokens", "completion_tokens", "wall_s", "cpu_s", "model_id",
    "model_file_sha256", "model_file_bytes", "decoding", "runtime",
    "threads", "cpu", "gpu",
)
_TYPES = {t.value for t in ExceptionType}
_SEVS = {s.value for s in Severity}


class RecordError(ValueError):
    """A run-record file that cannot be trusted as written."""


def _first_json_object(raw: str):
    """The first balanced `{...}` in `raw` that decodes as JSON, else None."""
    dec = json.JSONDecoder()
    i = raw.find("{")
    while i >= 0:
        try:
            obj, _ = dec.raw_decode(raw, i)
            return obj
        except json.JSONDecodeError:
            i = raw.find("{", i + 1)
    return None


def parse_completion(raw: str | None) -> Verdict | None:
    """Raw completion -> Verdict, or None (parse miss). Nothing is repaired.

    Accepted: the first JSON object in the text, with `verdict` exactly
    "PASS" or "FLAG" and `exceptions` a list whose every item has a `type`
    in the taxonomy and a `severity` in HIGH/MEDIUM/LOW. `line` is kept as
    written (default ""). One bad item makes the whole completion a miss.
    """
    if not raw:
        return None
    obj = _first_json_object(raw)
    if not isinstance(obj, dict) or obj.get("verdict") not in ("PASS", "FLAG"):
        return None
    items = obj.get("exceptions", [])
    if not isinstance(items, list):
        return None
    out = []
    for it in items:
        if (not isinstance(it, dict) or it.get("type") not in _TYPES
                or it.get("severity") not in _SEVS):
            return None
        line = it.get("line", "")
        if not isinstance(line, (str, int, float)):
            return None
        out.append(Exception_(type=it["type"], severity=it["severity"],
                              line=str(line), observed="", corrected="",
                              citation="", correction=""))
    return Verdict(verdict=obj["verdict"], exceptions=out)


def subset_order(task_ids: list[str], salt: str) -> list[str]:
    """Task ids in sha256(salt:task_id) order. Any prefix of this order is a
    sample that no score took part in choosing."""
    import hashlib
    return sorted(task_ids, key=lambda t: hashlib.sha256(
        f"{salt}:{t}".encode()).hexdigest())


def prompt_rows(pairs: list[tuple[Task, Task]]) -> list[dict]:
    """Prompt rows for (v0.2 task, v0.3 task) pairs, in the given order.
    A pair whose two prompts are byte-identical yields one row that names
    both versions. Rows carry no gold."""
    rows = []
    for a, b in pairs:
        if a.task_id != b.task_id:
            raise RecordError(f"unpaired tasks {a.task_id} / {b.task_id}")
        ma, mb = textpayload.messages(a), textpayload.messages(b)
        sa, sb = textpayload.prompt_sha256(ma), textpayload.prompt_sha256(mb)
        todo = ([([a, b], ma, sa)] if sa == sb
                else [([a], ma, sa), ([b], mb, sb)])
        for tasks, msgs, sha in todo:
            rows.append({
                "task_id": a.task_id,
                "benchmark_versions": [task_version(t) for t in tasks],
                "task_signatures": [t.signature for t in tasks],
                "prompt_version": textpayload.PROMPT_VERSION,
                "prompt_sha256": sha, "messages": msgs})
    return rows


def load_records(path: str | Path) -> dict[str, dict]:
    """Records keyed by prompt sha256. Strict; see the module docstring."""
    out: dict[str, dict] = {}
    model = None
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                raise RecordError(f"{path}:{n}: blank line")
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise RecordError(f"{path}:{n}: malformed JSON ({e})") from e
            missing = [k for k in REQUIRED if k not in r]
            if missing:
                raise RecordError(f"{path}:{n}: missing keys {missing}")
            if r["schema"] != RECORD_SCHEMA:
                raise RecordError(f"{path}:{n}: schema {r['schema']!r}")
            if r["prompt_sha256"] in out:
                raise RecordError(f"{path}:{n}: duplicate prompt "
                                  f"{r['prompt_sha256'][:12]}")
            key = (r["model_file_sha256"], json.dumps(r["decoding"], sort_keys=True))
            if model is None:
                model = key
            elif key != model:
                raise RecordError(f"{path}:{n}: a second model file or "
                                  "decoding setting in one run")
            out[r["prompt_sha256"]] = r
    return out


def cell_prompt_rows(tasks: list[Task], prompt_version: str) -> list[dict]:
    """Prompt rows for single-version tasks under a named prompt version
    (the R15 pilot). Tasks that render to a byte-identical prompt share one
    row naming every version and signature. Rows carry no gold."""
    rows: dict[str, dict] = {}
    for t in tasks:
        msgs = textpayload.messages(t, prompt_version)
        sha = textpayload.prompt_sha256(msgs)
        r = rows.setdefault(sha, {
            "task_id": t.task_id, "benchmark_versions": [],
            "task_signatures": [], "prompt_version": prompt_version,
            "prompt_sha256": sha, "messages": msgs})
        if r["task_id"] != t.task_id:
            raise RecordError(f"two tasks share prompt {sha[:12]}")
        v = task_version(t)
        if v not in r["benchmark_versions"]:
            r["benchmark_versions"].append(v)
            r["task_signatures"].append(t.signature)
    return list(rows.values())


def completion_for(task: Task, records: dict[str, dict],
                   prompt_version: str = textpayload.PROMPT_VERSION) -> dict | None:
    """The record that answers `task` under `prompt_version`, verified
    against the prompt rebuilt from the task. None when the run has not
    reached this task."""
    sha = textpayload.prompt_sha256(textpayload.messages(task, prompt_version))
    r = records.get(sha)
    if r is None:
        return None
    v = task_version(task)
    if (r["task_id"] != task.task_id or v not in r["benchmark_versions"]
            or task.signature not in r["task_signatures"]
            or r["prompt_version"] != prompt_version):
        raise RecordError(
            f"record {sha[:12]} does not belong to {task.task_id} v{v}")
    return r


def complete_prefix(order: list[str], by_id_a: dict, by_id_b: dict,
                    records: dict[str, dict]) -> int:
    """Length of the longest prefix of `order` answered on both versions."""
    n = 0
    for tid in order:
        if (completion_for(by_id_a[tid], records) is None
                or completion_for(by_id_b[tid], records) is None):
            break
        n += 1
    return n
