"""Harness tests: tiny-table metrics + checkpoint/resume semantics."""

import json

from click.testing import CliRunner

from plumb_eval.cli import cli
from plumb_eval.harness import (
    aggregate,
    load_predictions,
    load_tasks,
    mock_predictor,
    parse_verdict,
    render_table,
    run_predictor,
    score_task,
)
from plumb_forge.schema import (
    ContractContext,
    Exception_,
    ExceptionType,
    PayApplication,
    Severity,
    Task,
    Verdict,
)


def _exc(t: ExceptionType, sev: Severity, corrected: str = "c") -> Exception_:
    return Exception_(type=t, severity=sev, line="l", observed="o",
                      corrected=corrected, citation="", correction="")


def _task(task_id: str, expected: Verdict) -> Task:
    return Task(
        task_id=task_id, seed=1,
        payapp=PayApplication(lines=[], completed_stored=0.0,
                              less_retainage=0.0, prior_payments=0.0,
                              current_due=0.0),
        context=ContractContext(contract_sum=0.0, retainage_pct=0.0,
                                prior_cumulative={}),
        image_payapp_sha256="x", expected=expected, signature="s")


def _dump(path, rows) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(r.model_dump_json() + "\n")


def _pred(task_id, verdict) -> dict:
    return {"task_id": task_id, "verdict": verdict}


def _tiny_pair(tmp_path):
    tasks = [
        _task("a", Verdict(verdict="FLAG", exceptions=[
            _exc(ExceptionType.MATH_ERROR, Severity.HIGH, corrected="1500")])),
        _task("b", Verdict(verdict="FLAG", exceptions=[
            _exc(ExceptionType.RETAINAGE_ERROR, Severity.MEDIUM, corrected="")])),
        _task("c", Verdict(verdict="FLAG", exceptions=[
            _exc(ExceptionType.OVERPAYMENT, Severity.HIGH, corrected="999")])),
        _task("d", Verdict(verdict="PASS", exceptions=[])),
    ]
    task_path = tmp_path / "tasks.jsonl"
    pred_path = tmp_path / "preds.jsonl"
    _dump(task_path, tasks)
    preds = [
        _pred("a", {"verdict": "FLAG", "exceptions": [{
            "type": "MATH_ERROR", "severity": "HIGH", "line": "l",
            "observed": "o", "corrected": "1500", "citation": "", "correction": ""}]}),
        _pred("b", {"verdict": "FLAG", "exceptions": [{
            "type": "PERCENT_OVERSTATED", "severity": "LOW", "line": "l",
            "observed": "o", "corrected": "x", "citation": "", "correction": ""}]}),
        _pred("c", {"verdict": "PASS", "exceptions": []}),
        _pred("d", None),
    ]
    with open(pred_path, "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    return task_path, pred_path


def _metrics(task_path, pred_path):
    tasks = load_tasks(str(task_path))
    preds = load_predictions(str(pred_path))
    scores = [score_task(t, preds.get(t.task_id)) for t in tasks]
    return aggregate(scores, [t.expected for t in tasks],
                     [preds.get(t.task_id) for t in tasks])


def test_score_tiny_table(tmp_path):
    task_path, pred_path = _tiny_pair(tmp_path)
    m = _metrics(task_path, pred_path)

    assert m["n_tasks"] == 4
    assert m["n_exception_tasks"] == 3
    assert abs(m["parse_rate"] - 0.75) < 1e-9
    assert abs(m["severity_weighted_recall"] - 1.0 / 2.6) < 1e-9
    assert abs(m["precision"] - 0.5) < 1e-9
    assert abs(m["high_recall"] - 0.5) < 1e-9
    # Exact match counts every expected exception in the denominator: the
    # only one caught with the right figure is "a" (weight 1.0 / 2.6).
    assert abs(m["corrected_figure_exact_match"] - 1.0 / 2.6) < 1e-9
    assert m["arithmetic_error_recall"] == 1.0
    assert abs(m["false_positives_per_task"] - 0.25) < 1e-9
    assert "Severity-weighted recall" in render_table(m)
    from plumb_forge import BENCHMARK_VERSION
    assert f"| Benchmark version (gold) | {BENCHMARK_VERSION} |" in render_table(m)
    assert "| model | 0.385 | 0.500 | 0.500 | 0.750 |" in render_table(
        m, as_row=True)


def test_score_cli_smoke(tmp_path):
    task_path, pred_path = _tiny_pair(tmp_path)
    result = CliRunner().invoke(cli, ["score", "--tasks", str(task_path),
                                      "--predictions", str(pred_path)])
    assert result.exit_code == 0
    assert "Severity-weighted recall" in result.output
    assert "0.3846" in result.output


def test_checkpoint_resume_skips_done(tmp_path):
    tasks = [_task(f"t{i}", Verdict(verdict="PASS", exceptions=[]))
             for i in range(4)]
    task_path = tmp_path / "tasks.jsonl"
    out = tmp_path / "results.jsonl"
    _dump(task_path, tasks)
    loaded = load_tasks(str(task_path))
    predict = mock_predictor("oracle")

    n1, s1 = run_predictor(loaded, predict, out, workers=2)
    assert n1 == 4 and s1 == 0
    n2, s2 = run_predictor(loaded, predict, out, workers=2)
    assert n2 == 0 and s2 == 4
    assert set(load_predictions(str(out))) == {"t0", "t1", "t2", "t3"}


def test_checkpoint_resume_partial(tmp_path):
    tasks = [_task(f"t{i}", Verdict(verdict="PASS", exceptions=[]))
             for i in range(4)]
    task_path = tmp_path / "tasks.jsonl"
    out = tmp_path / "results.jsonl"
    _dump(task_path, tasks)
    with open(out, "w") as f:
        f.write(json.dumps(_pred("t0", {"verdict": "PASS", "exceptions": []})) + "\n")
        f.write(json.dumps(_pred("t1", None)) + "\n")
    loaded = load_tasks(str(task_path))

    n1, s1 = run_predictor(loaded, mock_predictor("oracle"), out, workers=2)
    assert n1 == 2 and s1 == 2


def test_mock_noisy_degrades(tmp_path):
    tasks = [_task(f"t{i}", Verdict(verdict="FLAG", exceptions=[
        _exc(ExceptionType.MATH_ERROR, Severity.HIGH)])) for i in range(8)]
    task_path = tmp_path / "tasks.jsonl"
    _dump(task_path, tasks)
    loaded = load_tasks(str(task_path))

    perfect = [score_task(t, mock_predictor("oracle")(t)) for t in loaded]
    assert aggregate(perfect, [t.expected for t in loaded],
                     [t.expected for t in loaded])["severity_weighted_recall"] == 1.0

    noisy = mock_predictor("noisy", seed=3, drop_rate=0.25, miss_rate=0.3,
                           phantom_rate=0.3)
    preds = {t.task_id: noisy(t) for t in loaded}
    scores = [score_task(t, preds[t.task_id]) for t in loaded]
    m = aggregate(scores, [t.expected for t in loaded],
                  [preds[t.task_id] for t in loaded])
    assert m["parse_rate"] < 1.0
    assert m["severity_weighted_recall"] < 1.0


def test_prefers_extended_forge_summarize(tmp_path, monkeypatch):
    task_path, pred_path = _tiny_pair(tmp_path)
    tasks = load_tasks(str(task_path))
    preds = load_predictions(str(pred_path))
    scores = [score_task(t, preds.get(t.task_id)) for t in tasks]
    expected = [t.expected for t in tasks]
    predicted = [preds.get(t.task_id) for t in tasks]

    import plumb_eval.harness as h
    forge_values = {"precision": 0.9, "high_recall": 0.8,
                    "corrected_figure_exact_match": 0.7}
    orig = h.summarize
    monkeypatch.setattr(h, "summarize", lambda rows: {**orig(rows), **forge_values})

    m = aggregate(scores, expected, predicted)
    assert m["precision"] == 0.9
    assert m["high_recall"] == 0.8
    assert m["corrected_figure_exact_match"] == 0.7


def test_parse_verdict_string():
    v = parse_verdict('{"verdict": "FLAG", "exceptions": [{"type": "MATH_ERROR",'
                      ' "severity": "HIGH", "line": "", "observed": "",'
                      ' "corrected": "", "citation": "", "correction": ""}]}')
    assert v is not None
    assert v.verdict == "FLAG"
    assert len(v.exceptions) == 1
    assert parse_verdict("{not json") is None
    assert parse_verdict(None) is None


def test_score_table_names_the_version_of_the_task_file(tmp_path):
    """A position-twin (v0.3) file is never reported under the v0.2 label."""
    from plumb_eval.cli import _score
    from plumb_forge.generate import benchmark_tasks
    for pos, v in ((None, "0.2"), (303, "0.3")):
        tasks = benchmark_tasks(777, 3, pos)
        tf = tmp_path / f"t{v}.jsonl"
        tf.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
        pf = tmp_path / f"p{v}.jsonl"
        pf.write_text("".join(json.dumps(
            {"task_id": t.task_id, "verdict": t.expected.model_dump(mode="json")})
            + "\n" for t in tasks))
        assert f"| Benchmark version (gold) | {v} |" in _score(str(tf), str(pf))
        row = _score(str(tf), str(pf), model="m", as_row=True)
        assert ("[benchmark v0.3]" in row) == (v == "0.3")
