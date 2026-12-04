"""Second prompt / second model family pilot (docs/DECISIONS.md R15).

A small, predeclared, descriptive pilot. It asks two things the R12 row
cannot: does the R12 reading (a 3B instruct model answers with a near
constant and sits below the cue floor) survive a second system prompt, and
does it survive a second model family. It is not a benchmark row and enters
no earlier Holm family.

Cells (model file, prompt version, benchmark version), all on the first
`N` task ids of the R10 hash order:

  phi-4-mini-instruct-q4_k_m   text-v1   v0.3, v0.4
  qwen2.5-3b-instruct-q4_k_m   text-v2   v0.3, v0.4
  qwen2.5-3b-instruct-q4_k_m   text-v1   v0.4

The qwen2.5-3b x text-v1 x v0.3 reference is the committed R12 run on the
same ids; no new call is made for it.
"""

from __future__ import annotations

from plumb_forge.schema import Task

from . import lmrow, recorder, textpayload

N = 60
MIN_N = 30
SALT = lmrow.SALT
PHI = "phi-4-mini-instruct-q4_k_m"
QWEN = "qwen2.5-3b-instruct-q4_k_m"
MODELS = {
    PHI: {
        "model_id": "bartowski/microsoft_Phi-4-mini-instruct-GGUF@"
                    "7ff82c2aaa4dde30121698a973765f39be5288c0:"
                    "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        "model_file_sha256":
            "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
        "model_file_bytes": 2491874688,
        "family": "Microsoft Phi-4-mini (3.8B)",
    },
    QWEN: {
        "model_id": "Qwen/Qwen2.5-3B-Instruct-GGUF@"
                    "7dabda4d13d513e3e842b20f0d435c732f172cbe:"
                    "qwen2.5-3b-instruct-q4_k_m.gguf",
        "model_file_sha256":
            "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
        "model_file_bytes": 2104932768,
        "family": "Alibaba Qwen2.5 (3B)",
    },
}
# One record file per run: completions.<run>.jsonl. A run is one model under
# one prompt version; its cells are the benchmark versions it answers.
RUNS = {
    f"{PHI}.text-v1": {"model": PHI, "prompt_version": "text-v1",
                       "versions": ("0.3", "0.4")},
    f"{QWEN}.text-v2": {"model": QWEN, "prompt_version": "text-v2",
                        "versions": ("0.3", "0.4")},
    f"{QWEN}.text-v1": {"model": QWEN, "prompt_version": "text-v1",
                        "versions": ("0.4",)},
}
REFERENCE = {"model": QWEN, "prompt_version": "text-v1", "version": "0.3",
             "records": "docs/artifacts/lm_zero_shot/completions."
                        f"{QWEN}.jsonl"}


def sample_ids(tasks: list[Task], n: int = N) -> list[str]:
    return recorder.subset_order([t.task_id for t in tasks], SALT)[:n]


def prompt_rows(run: str, by_version: dict[str, list[Task]],
                n: int = N) -> list[dict]:
    """Prompt rows for one run, task by task in sample order, so that any
    prefix of the file is a complete prefix of the sample."""
    spec = RUNS[run]
    if spec["prompt_version"] not in textpayload.PROMPT_VERSIONS:
        raise ValueError(spec["prompt_version"])
    by_id = {v: {t.task_id: t for t in by_version[v]} for v in spec["versions"]}
    rows = []
    for tid in sample_ids(by_version[spec["versions"][0]], n):
        rows.extend(recorder.cell_prompt_rows(
            [by_id[v][tid] for v in spec["versions"]], spec["prompt_version"]))
    return rows


def complete_prefix(run: str, by_version: dict[str, list[Task]],
                    records: dict[str, dict], n: int = N) -> int:
    spec = RUNS[run]
    by_id = {v: {t.task_id: t for t in by_version[v]} for v in spec["versions"]}
    k = 0
    for tid in sample_ids(by_version[spec["versions"][0]], n):
        if any(recorder.completion_for(by_id[v][tid], records,
                                       spec["prompt_version"]) is None
               for v in spec["versions"]):
            break
        k += 1
    return k
