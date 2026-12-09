"""The contamination monitor must be able to fail: planted leaks are caught,
clean sets read zero, and the benchmark CLI checks before it writes."""

import random

from click.testing import CliRunner

from plumb_forge import contamination as C
from plumb_forge import generate
from plumb_forge.cli import cli


def _gen(seed, n):
    rng = random.Random(seed)
    return [generate.task(rng, seed, n_exceptions=rng.choice([0, 1, 1, 2]),
                          difficulty=round(rng.random(), 2)) for _ in range(n)]


TRAIN = _gen(7, 60)
EVAL = _gen(777, 30)


def test_signature_of_matches_generator():
    for t in EVAL[:5]:
        assert C.signature_of(t) == t.signature == generate.signature(
            t.payapp, t.context)


def test_clean_reads_zero():
    r = C.report(TRAIN, EVAL)
    assert r["exact_overlap"] == 0 and r["near_duplicates"] == 0
    assert 0.0 <= r["template_overlap"] <= 1.0


def test_stale_stored_signature_does_not_hide_a_verbatim_copy():
    leak = C.plant_stale_signature_copy(EVAL[0])
    assert leak.signature != EVAL[0].signature
    assert C.split_overlap(TRAIN + [leak], EVAL) == 1
    # and a stale signature on the EVAL side does not hide it either
    assert C.split_overlap(TRAIN + [EVAL[1]],
                           [C.plant_stale_signature_copy(EVAL[1])]) == 1


def test_one_cent_copy_is_a_near_duplicate_not_an_exact_one():
    leaks = [C.plant_one_cent_copy(t) for t in EVAL[:10]]
    r = C.report(TRAIN + leaks, EVAL)
    assert r["exact_overlap"] == 0
    assert sorted(r["near_ids"]) == sorted(t.task_id for t in EVAL[:10])


def test_renamed_copy_is_caught_by_the_money_rule():
    t = C.plant_one_cent_copy(EVAL[0])
    for i, l in enumerate(t.payapp.lines):
        l.description = f"Item {i}"
    t.context.state = "ZZ"
    t.difficulty = round(1.0 - t.difficulty, 2)
    assert C.structural_key(t) != C.structural_key(EVAL[0])
    assert C.near_duplicates([t], EVAL[:1]) == [EVAL[0].task_id]


def test_money_vector_is_invariant_to_reordering():
    for t in EVAL[:10]:
        shuffled = t.model_copy(deep=True)
        shuffled.payapp.lines = list(reversed(shuffled.payapp.lines))
        shuffled.context.change_orders = list(
            reversed(shuffled.context.change_orders))
        assert C.money_vector(shuffled) == C.money_vector(t)


def test_composite_reorder_rename_copy_is_caught():
    """The round-80 evasion class: rename defeats the structural key and
    reordering defeated the positional money comparison. Every composite
    copy must now be a near-duplicate of its source."""
    for i, src in enumerate(EVAL):
        leak = C.plant_composite_copy(src, seed=i)
        # the structural key really is defeated: rename+state+difficulty
        assert C.structural_key(leak) != C.structural_key(src)
        # and the copy is verbatim in every money field, so only the
        # order-invariant money rule can catch it
        assert C.near_duplicates([leak], [src]) == [src.task_id]


def test_composite_copies_caught_inside_a_clean_train_set():
    leaks = [C.plant_composite_copy(t, seed=i) for i, t in enumerate(EVAL)]
    r = C.report(TRAIN + leaks, EVAL)
    assert r["exact_overlap"] == 0
    assert sorted(r["near_ids"]) == sorted(t.task_id for t in EVAL)


def test_composite_copy_beyond_tolerance_is_not_flagged():
    """Reordering must not collapse genuinely different tasks: a renamed,
    reordered task whose amounts moved past tol is not a near-duplicate."""
    t = C.plant_composite_copy(EVAL[0], seed=0)
    for l in t.payapp.lines:
        l.contract_amount += 10 * C.DEFAULT_TOL
        l.balance += 10 * C.DEFAULT_TOL
    assert C.near_duplicates([t], EVAL[:1]) == []


def test_far_perturbation_is_not_flagged_by_the_money_rule():
    t = EVAL[0].model_copy(deep=True)
    for i, l in enumerate(t.payapp.lines):
        l.description = f"Item {i}"
        l.contract_amount += 10 * C.DEFAULT_TOL
    assert C.near_duplicates([t], EVAL[:1]) == []


def _dump(tasks, path):
    path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))


def test_benchmark_cli_refuses_without_train(tmp_path):
    out = tmp_path / "d" / "bench.jsonl"
    r = CliRunner().invoke(cli, ["benchmark", "--n", "5", "--out", str(out),
                                 "--train", str(tmp_path / "missing.jsonl")])
    assert r.exit_code != 0 and not out.exists()
    r = CliRunner().invoke(cli, ["benchmark", "--n", "5", "--out", str(out),
                                 "--train", str(tmp_path / "missing.jsonl"),
                                 "--allow-missing-train"])
    assert r.exit_code == 0 and out.exists()
    assert "UNCHECKED" in r.output


def test_benchmark_cli_refuses_near_copy_and_writes_nothing(tmp_path):
    bench5 = _gen(777, 5)
    train = tmp_path / "train.jsonl"
    out = tmp_path / "d" / "bench.jsonl"
    _dump(TRAIN + [C.plant_one_cent_copy(bench5[3])], train)
    r = CliRunner().invoke(cli, ["benchmark", "--n", "5", "--out", str(out),
                                 "--train", str(train)])
    assert r.exit_code != 0 and not out.exists()
    _dump(TRAIN, train)
    r = CliRunner().invoke(cli, ["benchmark", "--n", "5", "--out", str(out),
                                 "--train", str(train)])
    assert r.exit_code == 0 and out.exists()
    assert "train_overlap=0 near_duplicates=0" in r.output


def test_leakprobe_cli(tmp_path):
    train, ev = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    _dump(TRAIN, train)
    _dump(EVAL, ev)
    r = CliRunner().invoke(cli, ["leakprobe", "--train", str(train),
                                 "--eval-file", str(ev)])
    assert r.exit_code == 0, r.output
    assert "planted one-cent: near=10/10" in r.output
    # a contaminated train set makes the clean leg fail
    _dump(TRAIN + [C.plant_one_cent_copy(EVAL[0])], train)
    r = CliRunner().invoke(cli, ["leakprobe", "--train", str(train),
                                 "--eval-file", str(ev)])
    assert r.exit_code != 0


def _gen_pass(seed, n):
    rng = random.Random(seed)
    return [generate.task(rng, seed, n_exceptions=0,
                          difficulty=round(rng.random(), 2), render_image=False)
            for _ in range(n)]


PASS_EVAL = _gen_pass(91, 20)


def _legacy_sorted_close(a, b, tol=C.DEFAULT_TOL):
    """R34's rejected sorted-position comparison, retained here only to prove
    that the adversarial fixture exercises the class it regressions against."""
    x, y = C.money_vector(a), C.money_vector(b)
    return len(x) == len(y) and all(abs(u - v) <= tol for u, v in zip(x, y))


def test_structural_only_generation_preserves_the_contamination_draw():
    """The audit may omit rendering because it consumes no RNG and the monitor
    reads no image field; pay-app/context bytes and signatures must be identical."""
    kwargs = dict(n_exceptions=1, difficulty=0.5)
    rendered = generate.task(random.Random(123), 123, render_image=True, **kwargs)
    structured = generate.task(random.Random(123), 123, render_image=False, **kwargs)
    assert structured.image_payapp_sha256 == ""
    assert rendered.image_payapp_sha256 != ""
    assert structured.payapp == rendered.payapp
    assert structured.context == rendered.context
    assert structured.expected == rendered.expected
    assert structured.signature == rendered.signature


def test_sorted_vector_crossover_evasion_is_caught_26_of_26():
    """26/26 within-tolerance tuple-order crossovers: the rejected R34 vector
    comparison misses every fixture, while exact one-to-one matching catches it."""
    missed_by_legacy = 0
    for i in range(26):
        src, leak = C.sorted_vector_crossover_fixture(EVAL[i % len(EVAL)], seed=i)
        assert C.structural_key(leak) != C.structural_key(src)
        assert not _legacy_sorted_close(src, leak)
        missed_by_legacy += 1
        assert C.money_match_kind(leak, src) == "canonical_tolerant_multiset"
        assert C.near_duplicates([leak], [src]) == [src.task_id]
    assert missed_by_legacy == 26


def test_zero_value_padding_evasion_is_caught_20_of_20_and_stays_pass():
    """The round-81 oracle-valid padding class: one exact zero schedule line
    plus one exact zero change order must not hide the copied payload."""
    assert len(PASS_EVAL) == 20
    for i, src in enumerate(PASS_EVAL):
        assert not src.expected.exceptions
        leak = C.plant_zero_padded_copy(src, seed=i)
        assert C._shape(leak) != C._shape(src)
        assert C.signature_of(leak) == leak.signature != src.signature
        from plumb_forge.verify import verify_task
        assert not verify_task(leak).exceptions
        assert C.money_match_kind(leak, src) == "zero_padded_tolerant_multiset"
        assert C.near_duplicates([leak], [src]) == [src.task_id]


def test_copied_noise_padding_subset_is_caught_and_can_stay_pass():
    """Copied non-zero structural noise with recomputed totals is a subset
    payload, not a benign independent task."""
    from plumb_forge.verify import verify_task
    for i, src in enumerate(PASS_EVAL):
        noise = PASS_EVAL[(i + 7) % len(PASS_EVAL)]
        leak = C.plant_noise_padded_copy(src, noise, seed=i)
        assert C._shape(leak) != C._shape(src)
        assert not verify_task(leak).exceptions
        assert C.money_match_kind(leak, src) == "embedded_line_subset"
        assert C.near_duplicates([leak], [src]) == [src.task_id]


def test_legitimate_zero_rows_on_independent_tasks_are_benign():
    """Zero rows are ignored as padding evidence; they do not themselves make
    two independent tasks near-duplicates."""
    for i, src in enumerate(PASS_EVAL):
        other = PASS_EVAL[(i + 1) % len(PASS_EVAL)]
        padded_independent = C.plant_zero_padded_copy(other, seed=i)
        assert C.near_duplicates([src], [padded_independent]) == []


def test_partial_structural_noise_without_complete_payload_is_benign():
    """One copied noise line alone is not a task-level embedded payload: the
    complete smaller non-zero line multiset must align before the subset rule fires."""
    src = PASS_EVAL[0]
    other = PASS_EVAL[1].model_copy(deep=True)
    copied = src.payapp.lines[0].model_copy(deep=True)
    copied.description = "single copied structural line"
    other.payapp.lines.append(copied)
    # Deliberately do not copy the rest of src's payload or recompute totals;
    # this control isolates the subset rule's complete-payload boundary.
    assert C._embedded_line_subset_match(src, other, C.DEFAULT_TOL) is False
    assert C.near_duplicates([src], [other]) == []


def test_zero_padded_copy_beyond_tolerance_is_not_flagged():
    leak = C.plant_zero_padded_copy(PASS_EVAL[0], seed=0)
    for line in leak.payapp.lines:
        if line.description != "Zero-value padding 0":
            line.contract_amount += 2 * C.DEFAULT_TOL
            line.balance += 2 * C.DEFAULT_TOL
    assert C.near_duplicates([leak], PASS_EVAL[:1]) == []
