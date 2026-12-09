"""Path-A eval I/O: version stamps on records, rows and the artifact, and
refusal to mix benchmark versions on resume. No MLX needed."""

import json
from pathlib import Path

import pytest
from plumb_forge import BENCHMARK_VERSION
from plumb_forge.schema import ExceptionType, Verdict
from plumb_forge.score import score_predictions
from plumb_forge.version import BenchmarkVersionError

from plumb_curriculum import evalrun
from plumb_curriculum.reward import render as render_proposal
from plumb_curriculum.schema import Proposal
from plumb_curriculum.textdata import build_eval_records

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mlx_eval_text.py"


def _records(tmp_path, n=4):
    src = tmp_path / "bench.jsonl"
    with open(src, "w") as f:
        for i in range(n):
            t = render_proposal(Proposal(
                seed=2000 + i, injections=[ExceptionType.MATH_ERROR],
                n_exceptions=1, difficulty=0.5))
            f.write(t.model_dump_json() + "\n")
    out = tmp_path / "records.jsonl"
    build_eval_records(src, out)
    return out


def _score_all(recs):
    """Oracle predictions through the same row builders the script uses."""
    results, outputs = [], []
    for rec in recs:
        gold = Verdict.model_validate(rec["expected_forge"])
        score = score_predictions(gold, gold)
        results.append(evalrun.scored_row(score))
        outputs.append(evalrun.prediction_row(
            rec, score, n_pred=len(gold.exceptions), n_exp=len(gold.exceptions)))
    return results, outputs


def test_scored_rows_and_artifact_carry_the_version(tmp_path):
    recs = evalrun.load_eval_records(_records(tmp_path))
    results, outputs = _score_all(recs)
    art = evalrun.build_artifact("t", "base", None, results, outputs)
    assert art["benchmark_version"] == BENCHMARK_VERSION == "0.2"
    assert art["n"] == 4 and len(art["results_accum"]) == 4
    for row in art["results_accum"] + art["per_prediction"]:
        assert row["benchmark_version"] == BENCHMARK_VERSION
    # the stamp does not disturb the summary
    assert art["metrics"]["corrected_figure_exact_match"] == 1.0
    assert art["metrics"]["n_tasks"] == 4.0


def test_limit_is_applied_after_the_version_check(tmp_path):
    assert len(evalrun.load_eval_records(_records(tmp_path), limit=2)) == 2


def test_records_built_before_the_stamp_are_refused(tmp_path):
    """A records file from the pre-v0.2 builder has no `benchmark_version`;
    its `expected_forge` is stale gold and must not be scored."""
    p = _records(tmp_path)
    old = [json.loads(ln) for ln in open(p)]
    for r in old:
        del r["benchmark_version"]
    p.write_text("".join(json.dumps(r) + "\n" for r in old))
    with pytest.raises(BenchmarkVersionError, match="unstamped"):
        evalrun.load_eval_records(p)


def test_records_of_another_version_are_refused(tmp_path):
    p = _records(tmp_path)
    old = [json.loads(ln) for ln in open(p)]
    old[0]["benchmark_version"] = "0.1"
    p.write_text("".join(json.dumps(r) + "\n" for r in old))
    with pytest.raises(BenchmarkVersionError, match="v0.1"):
        evalrun.load_eval_records(p)


def test_resume_roundtrip_same_version(tmp_path):
    recs = evalrun.load_eval_records(_records(tmp_path))
    r1, o1 = _score_all(recs[:2])
    path = tmp_path / "eval-t.json"
    assert evalrun.load_resume(path) is None
    path.write_text(json.dumps(evalrun.build_artifact("t", "b", None, r1, o1)))
    old = evalrun.load_resume(path)
    r2, o2 = _score_all(recs[2:])
    art = evalrun.build_artifact("t", "b", None, r2, o2, old)
    assert art["n"] == 4
    assert [o["task_id"] for o in art["per_prediction"]] == \
        [r["task_id"] for r in recs]


@pytest.mark.parametrize("mutate", [
    lambda a: a.pop("benchmark_version"),                   # pre-stamp artifact
    lambda a: a.__setitem__("benchmark_version", "0.1"),    # v0.1 artifact
    lambda a: a["results_accum"][0].pop("benchmark_version"),
    lambda a: a["per_prediction"][1].__setitem__("benchmark_version", "0.1"),
])
def test_resume_refuses_to_mix_versions(tmp_path, mutate):
    recs = evalrun.load_eval_records(_records(tmp_path))
    art = evalrun.build_artifact("t", "b", None, *_score_all(recs[:2]))
    mutate(art)
    path = tmp_path / "eval-t.json"
    path.write_text(json.dumps(art))
    with pytest.raises(BenchmarkVersionError):
        evalrun.load_resume(path)


def test_build_artifact_refuses_unstamped_rows(tmp_path):
    recs = evalrun.load_eval_records(_records(tmp_path))
    results, outputs = _score_all(recs)
    del results[0]["benchmark_version"]
    with pytest.raises(BenchmarkVersionError):
        evalrun.build_artifact("t", "b", None, results, outputs)


def test_the_eval_script_goes_through_these_helpers():
    """mlx_eval_text.py needs MLX and cannot run here, so pin the wiring:
    it must load records, resume and write the artifact through `evalrun`,
    and must not read the records file or assemble the artifact itself."""
    src = SCRIPT.read_text()
    for name in ("load_eval_records(", "load_resume(", "scored_row(",
                 "prediction_row(", "build_artifact("):
        assert name in src, name
    assert "open(opts.eval_file)" not in src
    assert '"results_accum":' not in src
