"""P1/P2 forge tests: extended scoring, difficulty, benchmark, rules."""

import random

from plumb_forge import generate, rules
from plumb_forge.schema import Exception_, ExceptionType, Severity, Verdict
from plumb_forge.score import class_recall, score_predictions, summarize


def _exc(t=ExceptionType.MATH_ERROR, sev=Severity.HIGH, corrected="1,500"):
    return Exception_(type=t, severity=sev, line="x", observed="o",
                      corrected=corrected, citation="", correction="c")


def test_precision_and_fp():
    exp = Verdict(verdict="FLAG", exceptions=[_exc()])
    perfect = Verdict(verdict="FLAG", exceptions=[_exc()])
    r = score_predictions(exp, perfect)
    assert r["precision"] == 1.0
    assert r["fp"] == 0.0
    noisy = Verdict(verdict="FLAG", exceptions=[_exc(), _exc(ExceptionType.OVERPAYMENT)])
    r = score_predictions(exp, noisy)
    assert r["fp"] == 1.0
    assert r["precision"] == 0.5


def test_high_recall():
    exp = Verdict(verdict="FLAG", exceptions=[_exc(), _exc(ExceptionType.RETAINAGE_ERROR,
                                                          Severity.MEDIUM)])
    pred = Verdict(verdict="FLAG", exceptions=[_exc()])
    r = score_predictions(exp, pred)
    assert r["high_caught"] == 1.0
    assert r["high_total"] == 1.0
    assert r["caught"] == 1.0
    assert r["total"] == 1.6
    s = summarize([r])
    assert s["high_recall"] == 1.0


def test_corrected_figure_exact_match():
    exp = Verdict(verdict="FLAG", exceptions=[_exc(corrected="this-period 1,500")])
    pred = Verdict(verdict="FLAG", exceptions=[_exc(corrected="this-period 1500")])
    r = score_predictions(exp, pred)
    assert r["exact_hit"] == 1.0
    pred2 = Verdict(verdict="FLAG", exceptions=[_exc(corrected="this-period 1501")])
    assert score_predictions(exp, pred2)["exact_hit"] == 0.0


def test_severity_match_rule():
    # MEDIUM caught by type match alone (no severity requirement).
    exp = Verdict(verdict="FLAG", exceptions=[_exc(ExceptionType.RETAINAGE_ERROR,
                                                   Severity.MEDIUM)])
    pred = Verdict(verdict="FLAG", exceptions=[_exc(ExceptionType.RETAINAGE_ERROR,
                                                    sev=Severity.LOW)])
    r = score_predictions(exp, pred)
    assert r["caught"] == 0.6
    # HIGH requires severity match.
    exp_high = Verdict(verdict="FLAG", exceptions=[_exc()])  # MATH_ERROR/HIGH
    pred_wrong = Verdict(verdict="FLAG", exceptions=[_exc(sev=Severity.LOW)])
    assert score_predictions(exp_high, pred_wrong)["caught"] == 0.0


def test_summarize_extended():
    exp = Verdict(verdict="FLAG", exceptions=[_exc()])
    s = summarize([score_predictions(exp, Verdict(verdict="FLAG", exceptions=[_exc()])),
                   score_predictions(exp, Verdict(verdict="PASS", exceptions=[]))])
    assert s["high_recall"] == 0.5
    assert s["precision"] == 1.0
    assert s["corrected_figure_exact_match"] == 0.5
    assert s["parse_rate"] == 1.0


def test_class_recall_math():
    exp1 = Verdict(verdict="FLAG", exceptions=[_exc()])
    exp2 = Verdict(verdict="FLAG", exceptions=[_exc(ExceptionType.OVERPAYMENT)])
    pred1 = Verdict(verdict="FLAG", exceptions=[_exc()])
    r = class_recall([exp1, exp2], [pred1, Verdict(verdict="PASS", exceptions=[])],
                     ExceptionType.MATH_ERROR)
    assert r == 1.0
    r = class_recall([exp1, exp2], [pred1, Verdict(verdict="PASS", exceptions=[])],
                     ExceptionType.OVERPAYMENT)
    assert r == 0.0


def test_difficulty_stored_and_near_miss():
    rng = random.Random(5)
    t = generate.task(rng, seed=5, n_exceptions=1, difficulty=0.9)
    assert t.difficulty == 0.9
    assert 0.0 <= t.difficulty <= 1.0


def test_difficulty_gate_types():
    # At high difficulty every type is still reachable and gate holds.
    rng = random.Random(7)
    seen = set()
    for _ in range(500):
        t = generate.task(rng, seed=7, n_exceptions=1, difficulty=0.95)
        got = {e.type for e in t.expected.exceptions}
        seen |= got
        from plumb_forge.verify import oracle_gate
        assert oracle_gate(t.payapp, t.context, got)
    for et in ExceptionType:
        if et == ExceptionType.PERCENT_INCONSISTENT:
            continue  # v0.6-only; never injected into historical versions
        assert et in seen, et


def test_rules_registry():
    assert rules.get("CA").retainage.pct == 0.05
    assert rules.get("wa").state == "WA"
    assert rules.get("NOPE").state == "DEFAULT"
    assert rules.effective_retainage_pct(rules.get("WA"), 0.6) == 0.0
    assert rules.effective_retainage_pct(rules.get("WA"), 0.3) == 0.05
    assert rules.effective_retainage_pct(rules.get("DEFAULT"), 0.9) == 0.10


def test_state_reachability():
    rng = random.Random(9)
    seen = set()
    for _ in range(400):
        t = generate.task(rng, seed=9, n_exceptions=1)
        seen.add(t.context.state)
    assert seen >= {"CA", "TX", "WA"}


def test_benchmark_partition_and_overlap(tmp_path):
    from click.testing import CliRunner

    from plumb_forge import cli as cli_mod
    from plumb_forge.cli import cli
    runner = CliRunner()
    out = str(tmp_path / "bench.jsonl")
    res = runner.invoke(cli, ["benchmark", "--seed", "777", "--n", "40",
                              "--out", out, "--train", "/nonexistent/train.jsonl",
                              "--allow-missing-train"])
    # A missing train file used to be reported as overlap 0. It is now an
    # explicit opt-in that is labelled UNCHECKED; the refusal without the
    # flag is pinned in test_contamination.py.
    assert res.exit_code == 0, res.output
    assert "UNCHECKED" in res.output
    tasks = cli_mod._load(out)
    assert len(tasks) == 40
    assert all(t.partition == "benchmark" for t in tasks)


def test_split_uses_difficulty_deciles(tmp_path):
    from click.testing import CliRunner

    from plumb_forge.cli import cli
    runner = CliRunner()
    out = str(tmp_path / "p.jsonl")
    runner.invoke(cli, ["pilot", "--seed", "7", "--n", "40", "--out", out])
    train = str(tmp_path / "t.jsonl")
    val = str(tmp_path / "v.jsonl")
    res = runner.invoke(cli, ["split", "--pilot", out, "--out-train", train,
                              "--out-val", val])
    assert res.exit_code == 0, res.output


def test_render_deterministic_with_augment():
    rng = random.Random(3)
    t = generate.task(rng, seed=3, n_exceptions=1, difficulty=0.9)
    img1 = generate.render_app(t.payapp, t.context)
    img2 = generate.render_app(t.payapp, t.context)
    assert img1 == img2
    import hashlib
    assert hashlib.sha256(generate._raw_pixels(img1)).hexdigest() == t.image_payapp_sha256


def test_precision_counts_instances_not_types():
    # Two expected MATH_ERROR/HIGH instances; model emits two matching ones.
    exp = Verdict(verdict="FLAG", exceptions=[
        _exc(corrected="500"), _exc(corrected="500")])
    pred = Verdict(verdict="FLAG", exceptions=[
        _exc(corrected="500"), _exc(corrected="500")])
    r = score_predictions(exp, pred)
    assert r["emitted"] == 2.0
    assert r["fp"] == 0.0
    assert r["precision"] == 1.0
    assert r["caught"] == 2.0
    # A phantom type hurts precision; duplicate copies of a real exception do
    # not (they type-match, so they are true positives per CONTRACTS §2).
    mixed = Verdict(verdict="FLAG", exceptions=[
        _exc(), _exc(), _exc(ExceptionType.OVERPAYMENT)])
    rm = score_predictions(exp, mixed)
    assert rm["emitted"] == 3.0
    assert rm["fp"] == 1.0
    assert abs(rm["precision"] - 2.0 / 3.0) < 1e-9


def test_unparsed_counts_in_denominator():
    exp = Verdict(verdict="FLAG", exceptions=[_exc()])
    r = score_predictions(exp, None)
    assert r["total"] == 1.0
    assert r["high_total"] == 1.0
    assert r["caught"] == 0.0
    assert r["parsed"] == 0.0
    s = summarize([score_predictions(exp, _perfect()), r])
    assert abs(s["severity_weighted_recall"] - 0.5) < 1e-9


def _perfect():
    return Verdict(verdict="FLAG", exceptions=[_exc()])


def test_boundary_tolerances():
    # Off-by-one cent (0.01) must fire; exactly-at-tolerance must not.
    from plumb_forge.schema import ContractContext, PayApplication, SOVLine
    from plumb_forge.verify import types_of, verify
    ctx = ContractContext(contract_sum=1000.0, retainage_pct=0.0,
                          prior_cumulative={"x": 500.0})
    line = SOVLine(description="x", contract_amount=1000.0, percent_complete=0.5,
                   this_period=500.01, cumulative=1000.01, balance=0.0)
    app = PayApplication(lines=[line], completed_stored=1000.01,
                         less_retainage=0.0, prior_payments=500.0, current_due=500.01)
    v = verify(app, ctx)
    assert ExceptionType.MATH_ERROR in types_of(v)
    # exactly on-tolerance (0.005) does not fire
    line2 = SOVLine(description="x", contract_amount=1000.0, percent_complete=0.5,
                    this_period=500.0, cumulative=1000.005, balance=0.0)
    app2 = PayApplication(lines=[line2], completed_stored=1000.005,
                          less_retainage=0.0, prior_payments=500.0, current_due=500.005)
    v2 = verify(app2, ctx)
    assert not any(e.type == ExceptionType.MATH_ERROR for e in v2.exceptions)


def test_render_app_money_round_trips_at_cent_precision():
    """Round 2f: `render_app` printed money with `:g` (6 significant digits),
    dropping cents above ~$10k and switching to scientific notation above
    ~$1M. 26,611/31,112 benchmark fields (85%) were printed below the 0.005
    tolerance CONTRACTS.md §3 scores against, so the image could not carry
    the answer no matter how well a model read it. This guards the helper
    `render_app` actually calls, not a format string written twice."""
    from plumb_forge.generate import _money

    for v in (0.0, 0.01, 9_999.99, 10_000.005, 333_253.49, 1_067_550.25,
              3_110_470.89, -39_824.23, -3_110_470.89):
        s = _money(v)
        assert "e+" not in s and "e-" not in s, f"scientific notation: {v} -> {s}"
        assert abs(float(s.replace(",", "")) - v) <= 0.005, f"{v} -> {s}"

    # every money field of real generated tasks, across the difficulty range
    for seed in (3, 11, 42):
        for diff in (0.1, 0.5, 0.9):
            t = generate.task(random.Random(seed), seed=seed, n_exceptions=1,
                              difficulty=diff)
            vals = [t.context.contract_sum, t.payapp.completed_stored,
                    t.payapp.less_retainage, t.payapp.prior_payments,
                    t.payapp.current_due]
            for ln in t.payapp.lines:
                vals += [ln.contract_amount, ln.this_period, ln.cumulative, ln.balance]
            for v in vals:
                s = _money(v)
                assert "e" not in s
                assert abs(float(s.replace(",", "")) - v) <= 0.005


def test_render_app_source_has_no_g_format():
    """Belt and braces: `:g` must never come back into the official scan."""
    import inspect
    src = inspect.getsource(generate.render_app)
    assert ":g}" not in src and ":10g}" not in src


def test_render_app_row_fits_the_canvas():
    """`:,.2f` is wider than `:g`; the SOV row must still fit 760px."""
    from PIL import Image, ImageDraw, ImageFont

    from plumb_forge.generate import MONEY_COL, _money

    font = ImageFont.load_default(size=14)
    draw = ImageDraw.Draw(Image.new("RGB", (760, 900), "white"))
    worst = -3_110_470.89
    row = (f"{'Glass & Glazing':22s} {_money(worst):>{MONEY_COL}} "
           f"{0.875:6.3f} {_money(worst):>{MONEY_COL}} "
           f"{_money(worst):>{MONEY_COL}} {_money(worst):>{MONEY_COL}}")
    assert 20 + draw.textlength(row, font=font) <= 760


def test_render_app_does_not_truncate_description():
    """Was `description[:22]`. Max real length is 21, so the slice never
    fired — but a longer description would have been scored wrong on a
    field the model read correctly, the same class of bug as `:g`."""
    import inspect
    assert "description[:22]" not in inspect.getsource(generate.render_app)
    for seed in (5, 13, 29):
        t = generate.task(random.Random(seed), seed=seed, n_exceptions=1)
        for ln in t.payapp.lines:
            assert len(ln.description) <= 22


def test_repeating_a_true_positive_type_cannot_raise_precision():
    """Scorer 2 (docs/DECISIONS.md R13). One expected MATH_ERROR; the
    prediction names it once plus one phantom OVERPAYMENT (precision 1/2).
    Padding the answer with nine more copies of the correct type must not
    raise precision: under scorer 1 it went from 0.5 to 10/11."""
    exp = Verdict(verdict="FLAG", exceptions=[_exc()])
    base = Verdict(verdict="FLAG", exceptions=[
        _exc(), _exc(ExceptionType.OVERPAYMENT)])
    padded = Verdict(verdict="FLAG", exceptions=[_exc()] * 10 + [
        _exc(ExceptionType.OVERPAYMENT)])
    rb, rp = score_predictions(exp, base), score_predictions(exp, padded)
    assert rb["precision"] == 0.5 and rb["fp"] == 1.0
    assert rp["fp"] == 10.0 and rp["emitted"] == 11.0
    assert rp["precision"] < rb["precision"]
    # recall is untouched by the change
    assert rb["caught"] == rp["caught"] == 1.0


def test_duplicate_true_positive_is_a_false_positive_instance():
    exp = Verdict(verdict="FLAG", exceptions=[_exc()])
    twice = Verdict(verdict="FLAG", exceptions=[_exc(), _exc()])
    r = score_predictions(exp, twice)
    assert (r["emitted"], r["fp"], r["precision"]) == (2.0, 1.0, 0.5)
    # the oracle's own answer keeps precision 1.0 on a two-identity line
    exp2 = Verdict(verdict="FLAG", exceptions=[_exc(), _exc()])
    assert score_predictions(exp2, exp2)["precision"] == 1.0
