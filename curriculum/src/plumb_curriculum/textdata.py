"""Text-only rendering of plumb tasks for the cheap curriculum study (Path A).

The object-level policy here is a small *text* model: it reads a structured
text rendering of the G702/G703 pay application + contract context (instead of
the rendered PNG) and emits the same verdict JSON the image path uses. The
oracle, the scoring, and the held-out benchmark are unchanged, so the
hand-seeded-vs-Ornith-vs-blended comparison isolates the *curriculum* effect at
~zero cost on a laptop (MLX-LoRA), while the multimodal 27B path (Path B)
remains the productization follow-up.

Rows are mlx-lm `messages`-format for ChatDataset (loss masked to the
assistant turn), matching the ReconForge pattern.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from plumb_forge.schema import Task
from plumb_forge.verify import regold
from plumb_forge.version import VERSION_KEY, tasks_version

SYSTEM_PROMPT_TEXT = (
    "You are a construction pay-application QC reviewer. You are given the "
    "G702 application summary and G703 schedule of values as structured text. "
    "Recompute every line's arithmetic and tie the G702 summary to the G703 "
    "schedule of values, retainage, prior payments, change orders, and "
    "waivers. Emit ONLY the verdict JSON: "
    '{"verdict": "PASS"|"FLAG", "exceptions": '
    "[{type, severity, line, observed, corrected, citation, correction}]}. "
    "type is one of MATH_ERROR, OVERPAYMENT, CO_EXCEEDED, TOTAL_MISMATCH, "
    "RETAINAGE_ERROR, PRIOR_PAYMENT_ERROR, WAIVER_MISSING, DOUBLE_COUNT, "
    "PERCENT_OVERSTATED. severity is HIGH, MEDIUM or LOW."
)

USER_TEXT_TEMPLATE = """APPLICATION AND CERTIFICATION FOR PAYMENT (G702)
1. Original contract sum: ${contract_sum:,.2f}
2. Total completed + stored: ${completed:,.2f}
4. Less retainage ({retainage:.0%}): ${less_retainage:,.2f}
6. Less prior payments: ${prior_payments:,.2f}
8. Current payment due: ${current_due:,.2f}

SCHEDULE OF VALUES (G703)
line | description                 | contract    | % complete | this period | cumulative  | balance
{lines}

CONTRACT CONTEXT
- State: {state}
- Prior approved cumulative by line: {prior}
- Approved change orders: {change_orders}
- Waiver coverage: ${waiver:,.2f}"""


def render_text(task: Task) -> str:
    """Structured-text rendering of a pay app (the Path-A 'image')."""
    payapp, ctx = task.payapp, task.context
    lines = []
    for i, line in enumerate(payapp.lines, 1):
        lines.append(
            f"{i:<4} | {line.description[:20]:<20} | {line.contract_amount:>11,.2f} | "
            f"{line.percent_complete:>10.3f} | {line.this_period:>11,.2f} | "
            f"{line.cumulative:>11,.2f} | {line.balance:>11,.2f}")
    prior = "; ".join(f"{k}={v:,.2f}" for k, v in sorted(ctx.prior_cumulative.items()))
    cos = "; ".join(f"{c.number} approved ${c.approved_amount:,.2f} "
                    f"applied ${c.applied_amount:,.2f}" for c in ctx.change_orders) or "none"
    return USER_TEXT_TEMPLATE.format(
        contract_sum=ctx.contract_sum,
        completed=payapp.completed_stored,
        retainage=ctx.retainage_pct,
        less_retainage=payapp.less_retainage,
        prior_payments=payapp.prior_payments,
        current_due=payapp.current_due,
        lines="\n".join(lines),
        state=ctx.state,
        prior=prior or "none",
        change_orders=cos,
        waiver=ctx.waiver_amount,
    )


def assistant_json(task: Task) -> str:
    """Target verdict JSON in the model-output contract (camelCase VerdictOut)."""
    from plumb_model.schema import VerdictOut
    v = task.expected
    return json.dumps(VerdictOut(
        verdict=v.verdict,
        exceptions=[
            {
                "type": e.type.value, "severity": e.severity.value,
                "line": e.line, "observed": e.observed,
                "corrected": e.corrected, "citation": e.citation,
                "correction": e.correction,
            }
            for e in v.exceptions
        ],
    ).model_dump(), separators=(",", ":"))


def build_dataset(tasks_jsonl: Path, out_dir: Path, val_fraction: float = 0.15,
                  seed: int = 7, max_tasks: int | None = None) -> dict:
    """Convert forge Task JSONL -> mlx-lm messages-format train/valid jsonl.

    Deterministic train/val split (by task signature) so all three curricula
    split identically. Returns stats.
    """
    tasks = []
    for line in tasks_jsonl.read_text().splitlines():
        if line.strip():
            tasks.append(Task.model_validate_json(line))
    if max_tasks:
        tasks = tasks[:max_tasks]
    tasks = sorted(tasks, key=lambda t: t.signature)
    rng = random.Random(seed)
    rng.shuffle(tasks)
    n_val = max(1, round(len(tasks) * val_fraction)) if len(tasks) > 1 else 0
    train, val = tasks[n_val:], tasks[:n_val]

    def rows(ts: list[Task]) -> list[dict]:
        return [{
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_TEXT},
                {"role": "user", "content": render_text(t)},
                {"role": "assistant", "content": assistant_json(t)},
            ],
        } for t in ts]

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ts in (("train", train), ("valid", val)):
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for row in rows(ts):
                f.write(json.dumps(row) + "\n")
    return {"train": len(train), "valid": len(val), "out_dir": str(out_dir)}


def build_eval_records(benchmark_jsonl: Path, out: Path) -> dict:
    """Write benchmark Task JSONL to text records {task_id, difficulty,
    text, expected_forge, benchmark_version} for the Path-A eval.

    expected_forge is the forge Verdict (dict) - scoring uses the same
    score_predictions as the image path. It is the gold *recomputed by the
    oracle* (`plumb_forge.verify.regold`), never the stored `expected`
    copied through: a benchmark v0.1 file (lossy `:g` gold figures, as still
    published on the Hub) therefore yields v0.2 `expected_forge`. `regold`
    raises if the stored exception types disagree with the oracle, so a
    benchmark the oracle does not own is refused rather than re-labelled.
    Each record is stamped with the benchmark version its gold belongs to;
    `scripts/mlx_eval_text.py` refuses records without the current stamp.
    """
    tasks = [Task.model_validate_json(line)
             for line in benchmark_jsonl.read_text().splitlines()
             if line.strip()]
    n_stale = regold(tasks)
    # The version of the task file. A position-twin (v0.3) file yields v0.3
    # records, which the Path A eval (pinned to the default version) refuses.
    version = tasks_version(tasks, str(benchmark_jsonl))
    recs = [{
        "task_id": t.task_id,
        "difficulty": t.difficulty,
        "text": render_text(t),
        "expected_forge": t.expected.model_dump(mode="json"),
        VERSION_KEY: version,
    } for t in tasks]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return {"n": len(recs), "out": str(out), "regolded": n_stale,
            VERSION_KEY: version}
