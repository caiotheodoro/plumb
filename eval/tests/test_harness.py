"""Harness tests: tiny-table metrics + checkpoint/resume semantics."""

import json

from click.testing import CliRunner
from plumb_forge.schema import (
    ContractContext,
    Exception_,
    ExceptionType,
    PayApplication,
    Severity,
    Task,
    Verdict,
)

from plumb_eval.cli import cli
from plumb_eval.harness import (
    HarnessInputError,
    HarnessPredictionError,
    aggregate,
    load_predictions,
    load_tasks,
    mock_predictor,
    parse_verdict,
    render_table,
    run_predictor,
    score_task,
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


def _pred(task_id, verdict, version: str | None = "0.2") -> dict:
    """A prediction row. Stamped by default, as run_predictor writes rows;
    pass version=None for the pre-stamp adversarial shape."""
    row = {"task_id": task_id, "verdict": verdict}
    if version is not None:
        row["benchmark_version"] = version
    return row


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
    preds = load_predictions(str(pred_path), "0.2")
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
    assert set(load_predictions(str(out), "0.2")) == {"t0", "t1", "t2", "t3"}


def test_checkpoint_resume_partial(tmp_path):
    tasks = [_task(f"t{i}", Verdict(verdict="PASS", exceptions=[]))
             for i in range(4)]
    task_path = tmp_path / "tasks.jsonl"
    out = tmp_path / "results.jsonl"
    _dump(task_path, tasks)
    # Pre-existing rows are valid checkpoint rows: version-stamped, as
    # run_predictor writes them (CONTRACTS §6).
    from plumb_forge.version import BENCHMARK_VERSION
    with open(out, "w") as f:
        for p in (_pred("t0", {"verdict": "PASS", "exceptions": []}),
                  _pred("t1", None)):
            p["benchmark_version"] = BENCHMARK_VERSION
            f.write(json.dumps(p) + "\n")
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
    preds = load_predictions(str(pred_path), "0.2")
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
    from plumb_forge.generate import benchmark_tasks

    from plumb_eval.cli import _score
    for pos, v in ((None, "0.2"), (303, "0.3")):
        tasks = benchmark_tasks(777, 3, pos)
        tf = tmp_path / f"t{v}.jsonl"
        tf.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
        pf = tmp_path / f"p{v}.jsonl"
        pf.write_text("".join(json.dumps(
            {"task_id": t.task_id, "benchmark_version": v,
             "verdict": t.expected.model_dump(mode="json")})
            + "\n" for t in tasks))
        assert f"| Benchmark version (gold) | {v} |" in _score(str(tf), str(pf))
        row = _score(str(tf), str(pf), model="m", as_row=True)
        assert ("[benchmark v0.3]" in row) == (v == "0.3")


# --- adversarial contract fixtures (CONTRACTS §1, §6) -----------------------


def _stamped_tasks_file(tmp_path, n=4, position_seed=None):
    """A tiny task file; position_seed=303 makes it a v0.3 position twin."""
    from plumb_forge.generate import benchmark_tasks
    tasks = benchmark_tasks(777, n, position_seed)
    tf = tmp_path / "tasks.jsonl"
    tf.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    return tf, tasks


def test_rows_written_carry_benchmark_version(tmp_path):
    """Every row the harness writes is stamped with the task file's version."""
    tf, tasks = _stamped_tasks_file(tmp_path)
    out = tmp_path / "results.jsonl"
    run_predictor(load_tasks(str(tf)), mock_predictor("oracle"), out, workers=2)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert rows and all(r["benchmark_version"] == "0.2" for r in rows)


def test_rows_written_carry_position_twin_version(tmp_path):
    """A v0.3 task file produces v0.3-stamped rows, never v0.2 ones."""
    tf, tasks = _stamped_tasks_file(tmp_path, position_seed=303)
    out = tmp_path / "results.jsonl"
    run_predictor(load_tasks(str(tf)), mock_predictor("oracle"), out, workers=2)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert rows and all(r["benchmark_version"] == "0.3" for r in rows)


def test_resume_refuses_unstamped_rows(tmp_path):
    """A results file written before the stamp existed is not resumable."""
    import pytest
    from plumb_forge.version import BenchmarkVersionError
    tf, tasks = _stamped_tasks_file(tmp_path)
    out = tmp_path / "results.jsonl"
    out.write_text(json.dumps(
        {"task_id": tasks[0].task_id,
         "verdict": {"verdict": "PASS", "exceptions": []}}) + "\n")
    with pytest.raises(BenchmarkVersionError, match="unstamped"):
        run_predictor(load_tasks(str(tf)), mock_predictor("oracle"), out)


def test_resume_refuses_wrong_version_rows(tmp_path):
    """v0.3 rows must not mix into a v0.2 results file (or vice versa)."""
    import pytest
    from plumb_forge.version import BenchmarkVersionError
    tf, tasks = _stamped_tasks_file(tmp_path)
    out = tmp_path / "results.jsonl"
    out.write_text(json.dumps(
        {"task_id": tasks[0].task_id, "benchmark_version": "0.3",
         "verdict": {"verdict": "PASS", "exceptions": []}}) + "\n")
    with pytest.raises(BenchmarkVersionError, match="v0.3"):
        run_predictor(load_tasks(str(tf)), mock_predictor("oracle"), out)


def test_mixed_version_task_file_refused(tmp_path):
    """One summary over fixed- and random-position tasks is not a score."""
    import pytest
    from plumb_forge.generate import benchmark_tasks
    from plumb_forge.version import BenchmarkVersionError
    v2 = benchmark_tasks(777, 2, None)
    v3 = benchmark_tasks(777, 2, 303)
    tf = tmp_path / "mixed.jsonl"
    tf.write_text("".join(t.model_dump_json() + "\n" for t in [*v2, *v3]))
    with pytest.raises(BenchmarkVersionError):
        run_predictor(load_tasks(str(tf)), mock_predictor("oracle"),
                      tmp_path / "out.jsonl")


def test_crashing_predictor_propagates_exactly(tmp_path):
    """A child evaluation failure is never degraded to a parse-miss row."""
    import pytest
    tf, tasks = _stamped_tasks_file(tmp_path)
    out = tmp_path / "results.jsonl"
    loaded = load_tasks(str(tf))
    victim = loaded[1].task_id

    class Boom(Exception):
        pass

    def flaky(task):
        if task.task_id == victim:
            raise Boom("provider endpoint died")
        return task.expected

    with pytest.raises(HarnessPredictionError) as ei:
        run_predictor(loaded, flaky, out, workers=2)
    err = ei.value
    # The failure is exact: original exception type chained, task id named.
    assert isinstance(err.__cause__, Boom)
    assert "provider endpoint died" in str(err.__cause__)
    assert [tid for tid, _ in err.failures] == [victim]
    # No fabricated row for the crashed task; good rows stayed checkpointed.
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert victim not in {r["task_id"] for r in rows}
    assert {r["task_id"] for r in rows} == {t.task_id for t in loaded} - {victim}
    # After the fix the run resumes: only the crashed task is re-attempted.
    n_ran, n_skipped = run_predictor(loaded, mock_predictor("oracle"), out,
                                   workers=2)
    assert n_ran == 1 and n_skipped == len(loaded) - 1
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert {r["task_id"] for r in rows} == {t.task_id for t in loaded}


def test_returned_garbage_is_a_parse_miss_not_a_crash(tmp_path):
    """The failure/parse-miss boundary: returning garbage is model behavior
    (a scored miss); raising is harness failure (an error)."""
    tf, tasks = _stamped_tasks_file(tmp_path)
    out = tmp_path / "results.jsonl"

    def garbage(task):
        return {"verdict": "not-a-verdict", "exceptions": "nope"}

    n_ran, _ = run_predictor(load_tasks(str(tf)), garbage, out, workers=2)
    assert n_ran == len(tasks)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert all(r["verdict"] is None for r in rows)


def test_verdict_vocabulary_is_closed():
    """CONTRACTS §1 declares exactly PASS/FLAG; everything else is invalid."""
    import pytest
    from pydantic import ValidationError
    for bad in ("MAYBE", "pass", "flag", "", "PASS ", "FLAG\n", "REVIEW"):
        with pytest.raises(ValidationError):
            Verdict(verdict=bad, exceptions=[])
    for good in ("PASS", "FLAG"):
        assert Verdict(verdict=good, exceptions=[]).verdict == good


def test_out_of_vocabulary_verdict_is_a_parse_miss():
    """An out-of-vocabulary verdict string never reaches the scorer."""
    body = ('"exceptions": [{"type": "MATH_ERROR", "severity": "HIGH",'
            ' "line": "", "observed": "", "corrected": "", "citation": "",'
            ' "correction": ""}]')
    assert parse_verdict('{"verdict": "MAYBE", ' + body + '}') is None
    assert parse_verdict('{"verdict": "pass", ' + body + '}') is None
    assert parse_verdict('{"verdict": "FLAG", ' + body + '}') is not None


# --- adversarial: scoring validates stamps exactly as resume does ---------


def _v3_pair(tmp_path):
    """A v0.3 position-twin task file and its correctly stamped predictions."""
    sub = tmp_path / "v3"
    sub.mkdir(exist_ok=True)
    tf, tasks = _stamped_tasks_file(sub, position_seed=303)
    pf = tmp_path / "preds.jsonl"
    pf.write_text("".join(json.dumps(
        {"task_id": t.task_id, "benchmark_version": "0.3",
         "verdict": t.expected.model_dump(mode="json")})
        + "\n" for t in tasks))
    return tf, pf


def test_scoring_refuses_unstamped_rows(tmp_path):
    """A predictions file written before the stamp existed must not score:
    the same rows resume validation refuses cannot reach the table either."""
    import pytest
    from plumb_forge.version import BenchmarkVersionError

    from plumb_eval.cli import _score
    tf, tasks = _stamped_tasks_file(tmp_path)
    pf = tmp_path / "preds.jsonl"
    pf.write_text(json.dumps(
        {"task_id": tasks[0].task_id,
         "verdict": {"verdict": "PASS", "exceptions": []}}) + "\n")
    with pytest.raises(BenchmarkVersionError, match="unstamped"):
        _score(str(tf), str(pf))
    result = CliRunner().invoke(cli, ["score", "--tasks", str(tf),
                                      "--predictions", str(pf)])
    assert result.exit_code != 0


def test_scoring_refuses_wrong_version_rows_both_directions(tmp_path):
    """v0.3 rows against v0.2 gold and v0.2 rows against v0.3 gold are both
    silent cross-benchmark mixtures; scoring must refuse each direction."""
    import pytest
    from plumb_forge.version import BenchmarkVersionError

    from plumb_eval.cli import _score
    tf2, tasks = _stamped_tasks_file(tmp_path)
    tf3, pf3 = _v3_pair(tmp_path)

    pf_wrong = tmp_path / "wrong.jsonl"
    pf_wrong.write_text(json.dumps(
        {"task_id": tasks[0].task_id, "benchmark_version": "0.3",
         "verdict": {"verdict": "PASS", "exceptions": []}}) + "\n")
    with pytest.raises(BenchmarkVersionError, match="v0.3"):
        _score(str(tf2), str(pf_wrong))

    rows = [json.loads(ln) for ln in pf3.read_text().splitlines()]
    pf_v2shape = tmp_path / "v2shape.jsonl"
    pf_v2shape.write_text("".join(json.dumps({**r, "benchmark_version": "0.2"})
                                  + "\n" for r in rows))
    with pytest.raises(BenchmarkVersionError, match="v0.2"):
        _score(str(tf3), str(pf_v2shape))


def test_scoring_refuses_a_single_bad_row_among_good_ones(tmp_path):
    """The check is per-row, not per-file: one unstamped row in a stamped
    file poisons the score exactly as it poisons a resume."""
    import pytest
    from plumb_forge.version import BenchmarkVersionError

    from plumb_eval.cli import _score
    tf, tasks = _stamped_tasks_file(tmp_path)
    lines = []
    for i, t in enumerate(tasks):
        row = {"task_id": t.task_id,
               "verdict": t.expected.model_dump(mode="json")}
        if i != len(tasks) - 1:
            row["benchmark_version"] = "0.2"
        lines.append(json.dumps(row))
    pf = tmp_path / "preds.jsonl"
    pf.write_text("\n".join(lines) + "\n")
    with pytest.raises(BenchmarkVersionError, match="unstamped"):
        _score(str(tf), str(pf))


def test_scoring_accepts_correctly_stamped_rows_roundtrip(tmp_path):
    """Rows run_predictor writes score without complaint on either version:
    the writer and the scorer agree on the stamp, v0.2 and v0.3 alike."""
    from plumb_eval.cli import _score
    for pos in (None, 303):
        tf, tasks = _stamped_tasks_file(tmp_path, position_seed=pos)
        out = tmp_path / f"results{pos}.jsonl"
        run_predictor(load_tasks(str(tf)), mock_predictor("oracle"), out,
                      workers=2)
        table = _score(str(tf), str(out))
        assert "1.0000" in table  # oracle predictor, perfect recall


def test_scoring_rejects_unknown_version_stamp(tmp_path):
    """A row stamped with a version string the tree does not know is not a
    v0.2 row either; it must not pass silently."""
    import pytest
    from plumb_forge.version import BenchmarkVersionError

    from plumb_eval.cli import _score
    tf, tasks = _stamped_tasks_file(tmp_path)
    pf = tmp_path / "preds.jsonl"
    pf.write_text(json.dumps(
        {"task_id": tasks[0].task_id, "benchmark_version": "9.9",
         "verdict": {"verdict": "PASS", "exceptions": []}}) + "\n")
    with pytest.raises(BenchmarkVersionError):
        _score(str(tf), str(pf))


# --- adversarial: structured input errors, id uniqueness, overwrite --------


def test_malformed_prediction_jsonl_is_a_structured_input_error(tmp_path):
    """The round-75 probe hit a raw JSONDecodeError. The scorer now names
    file and JSONL line in a HarnessInputError, and the CLI prints a click
    error rather than a traceback."""
    import pytest

    from plumb_eval.cli import _score
    tf, tasks = _stamped_tasks_file(tmp_path)
    pf = tmp_path / "broken.jsonl"
    pf.write_text('{"task_id": ' + "\n")
    with pytest.raises(HarnessInputError) as ei:
        _score(str(tf), str(pf))
    err = ei.value
    assert err.path == str(pf) and err.line == 1
    assert "malformed JSON" in err.problem

    result = CliRunner().invoke(cli, ["score", "--tasks", str(tf),
                                      "--predictions", str(pf)])
    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert f"{pf}:1: malformed JSON" in result.output


def test_malformed_task_jsonl_is_a_structured_input_error(tmp_path):
    import pytest
    tf = tmp_path / "tasks.jsonl"
    tf.write_text('{"task_id": ' + "\n")
    with pytest.raises(HarnessInputError) as ei:
        load_tasks(str(tf))
    assert ei.value.line == 1 and "malformed JSON" in ei.value.problem


def test_duplicate_prediction_ids_are_refused_not_overwritten(tmp_path):
    import pytest
    row = _pred("same", {"verdict": "PASS", "exceptions": []})
    pf = tmp_path / "dupes.jsonl"
    pf.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(HarnessInputError) as ei:
        load_predictions(str(pf), "0.2")
    assert ei.value.line == 2
    assert "duplicate prediction task_id" in ei.value.problem


def test_unknown_prediction_ids_are_refused_by_public_scoring(tmp_path):
    """Missing predictions score as misses; foreign rows do not. An unknown
    id means the predictions file belongs to another task file (or is corrupt)
    and must not be silently ignored."""
    import pytest

    from plumb_eval.cli import _score
    tf, tasks = _stamped_tasks_file(tmp_path)
    pf = tmp_path / "foreign.jsonl"
    pf.write_text(json.dumps(_pred(
        "not-in-this-task-file", {"verdict": "PASS", "exceptions": []})) + "\n")
    with pytest.raises(HarnessInputError, match="unknown prediction task_id"):
        _score(str(tf), str(pf))


def test_prediction_rows_must_have_ids(tmp_path):
    import pytest
    pf = tmp_path / "missing-id.jsonl"
    pf.write_text(json.dumps({"benchmark_version": "0.2", "verdict": None}) + "\n")
    with pytest.raises(HarnessInputError, match="no non-empty string task_id"):
        load_predictions(str(pf), "0.2")


def test_duplicate_task_ids_are_refused(tmp_path):
    import pytest
    t = _task("same", Verdict(verdict="PASS", exceptions=[]))
    tf = tmp_path / "tasks.jsonl"
    _dump(tf, [t, t])
    with pytest.raises(HarnessInputError, match="duplicate task_id"):
        run_predictor(load_tasks(str(tf)), mock_predictor("oracle"),
                      tmp_path / "out.jsonl")


def test_resume_refuses_duplicate_and_unknown_checkpoint_ids(tmp_path):
    """A checkpoint cache follows the same identity rules as scoring input:
    duplicated rows are ambiguous and foreign rows mean the wrong cache."""
    import pytest
    tasks = [_task(f"t{i}", Verdict(verdict="PASS", exceptions=[]))
             for i in range(2)]
    for rows, match in (
            ([_pred("t0", None), _pred("t0", None)], "duplicate prediction"),
            ([_pred("ghost", None)], "unknown prediction")):
        out = tmp_path / ("out-dupe.jsonl" if "dupe" in match else "out-unknown.jsonl")
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(HarnessInputError, match=match):
            run_predictor(tasks, mock_predictor("oracle"), out)
        # Refusal happens before truncation or append: the bad cache is evidence.
        assert len(out.read_text().splitlines()) == len(rows)


def test_resume_false_overwrites_instead_of_appending_duplicates(tmp_path):
    tasks = [_task(f"t{i}", Verdict(verdict="PASS", exceptions=[]))
             for i in range(4)]
    out = tmp_path / "results.jsonl"
    run_predictor(tasks, mock_predictor("oracle"), out, workers=2)
    n_ran, n_skipped = run_predictor(tasks, mock_predictor("oracle"), out,
                                     workers=2, resume=False)
    assert (n_ran, n_skipped) == (4, 0)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert len(rows) == 4
    assert len({r["task_id"] for r in rows}) == 4


def test_zero_emission_precision_is_null_and_rendered_na(tmp_path):
    """A valid PASS prediction emits zero exceptions. Its precision is
    undefined, so machine-readable output is null and the table says n/a."""
    tasks = [
        _task("flag", Verdict(verdict="FLAG", exceptions=[
            _exc(ExceptionType.MATH_ERROR, Severity.HIGH)])),
        _task("pass", Verdict(verdict="PASS", exceptions=[])),
    ]
    preds = {t.task_id: Verdict(verdict="PASS", exceptions=[]) for t in tasks}
    scores = [score_task(t, preds[t.task_id]) for t in tasks]
    m = aggregate(scores, [t.expected for t in tasks],
                  [preds[t.task_id] for t in tasks])
    assert m["precision"] is None and m["n_emitted"] == 0.0
    assert '"precision": null' in json.dumps(m)
    assert "| Precision | n/a |" in render_table(m)
    assert "| model | 0.000 | 0.000 | n/a | 1.000 |" in render_table(
        m, as_row=True)
