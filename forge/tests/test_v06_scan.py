import random

from plumb_forge.generate import _valid_app, signature
from plumb_forge.schema import Task, Verdict
from plumb_forge.v06_comparator import template_ocr_decimal_predict
from plumb_forge.v06_generate import generate_v06_tasks
from plumb_forge.v06_oracle import verify_v06
from plumb_forge.v06_oracle_independent import verify_v06_independent
from plumb_forge.v06_render import legibility_check, render_packet
from plumb_forge.v06_spec import PAPER_TOKEN_BUDGET, MODEL, STOP_RULES
from plumb_forge.v06_score import scan_context_only_predict
from plumb_forge.v06_validate import mutate_task


def tiny_task(seed=1):
    payapp, ctx = _valid_app(random.Random(seed), 0.5)
    ctx.prior_payment_certified = payapp.prior_payments
    for line in payapp.lines:
        line.percent_complete = round(line.cumulative / line.contract_amount, 3)
    return Task(task_id="v06-test", seed=seed, payapp=payapp, context=ctx,
                image_payapp_sha256="", expected=Verdict(verdict="PASS"),
                signature=signature(payapp, ctx), benchmark_version="0.6",
                position_seed=2, cue_seed=3, layout_seed=4)


def test_v06_schema_rejects_nan_and_missing_evidence():
    t = tiny_task()
    nan = mutate_task(t, "nan_money")
    assert verify_v06(nan.payapp, nan.context).invalid_reasons
    missing = mutate_task(t, "missing_money")
    assert "missing:ctx.prior_payment_certified" in verify_v06(missing.payapp, missing.context).invalid_reasons


def test_v06_dual_oracles_agree_on_generated_tasks():
    tasks, metas, _ = generate_v06_tasks(99101, 99303, 99404, 99505, n=3)
    for task in tasks:
        prod = verify_v06(task.payapp, task.context)
        bad, ind = verify_v06_independent(task.payapp, task.context)
        assert not prod.invalid_reasons
        assert not bad
        assert prod.verdict.verdict == ind.verdict
        assert sorted((e.type, e.severity, e.line) for e in prod.verdict.exceptions) == \
            sorted((e.type, e.severity, e.line) for e in ind.exceptions)


def test_v06_render_legibility_and_template_comparator():
    tasks, metas, rendered = generate_v06_tasks(99102, 99304, 99405, 99506, n=1)
    task = tasks[0]
    leg = legibility_check(task, rendered[0])
    assert leg["ok"]
    pred, info = template_ocr_decimal_predict(rendered[0].pngs)
    assert pred is not None
    assert sorted(e.type for e in pred.exceptions) == sorted(e.type for e in task.expected.exceptions)


def test_v06_freeze_token_budget_and_mmproj_are_explicit():
    assert PAPER_TOKEN_BUDGET["paper_feasible"]
    assert PAPER_TOKEN_BUDGET["estimated_total"] <= PAPER_TOKEN_BUDGET["context_tokens"]
    names = [x["name"] for x in MODEL["files"]]
    assert "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf" in names
    assert all(x["sha256"] and x["bytes"] for x in MODEL["files"])


def test_v06_full_stop_rules_cover_retry_crash_and_no_edit():
    text = "\n".join(STOP_RULES.values())
    for needle in ("40-attempt", "second crash", "No prompt", "frame-enlargement", "Three retries"):
        assert needle in text


def test_v06_context_only_control_reads_no_images_or_gold():
    task = tiny_task()
    task.context.waiver_amount = 0.0
    task.payapp.current_due = 10.0
    pred = scan_context_only_predict(task)
    assert [e.type.value for e in pred.exceptions] == ["WAIVER_MISSING"]
