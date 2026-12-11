"""Claims gate: README numbers come from result files, not from memory."""

import re
from pathlib import Path

from plumb_eval import status

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text()


def test_readme_status_block_equals_a_fresh_render():
    assert status.current_block(README) == status.render()


def test_gate_fails_when_one_readme_number_moves_by_a_hundredth():
    """Negative control for the gate itself."""
    block = status.current_block(README)
    m = re.search(r"\d\.\d{3}", block)
    moved = f"{float(m.group()) + 0.01:.3f}"
    mutated = block[:m.start()] + moved + block[m.end():]
    assert mutated != status.render()


def test_readme_prices_come_from_priced_json():
    """The generated payer-side stakes sentence is rebuilt from PRICED.json."""
    pr = _json("PRICED.json")
    rows = pr["rows"]["v0.4"]
    ap, fa, rp = rows["always_pass"], rows["flag_all"], rows["rule_program"]
    wage = pr["inputs"]["reviewer_wage_usd_per_hour"]["value"]

    def money(x):
        return f"${x:,.2f}"

    def ci(x):
        return f"[{x[0]:.3f}, {x[1]:.3f}]"

    sentence = (
        "For the payer-side reviewer of a monthly G702/G703, on benchmark v0.4: "
        f"passing every form as filed lets through {money(ap['missed_usd_per_form'])} "
        f"of synthetic misstatement per form {ci(ap['missed_usd_per_form_ci95'])}; "
        f"flagging every type costs {fa['review_hours_per_form']:.3f} reviewer-hours "
        f"per form ({money(fa['review_usd_per_form'])} at the BLS-sourced "
        f"${wage:.2f}/hour, BLS median for construction managers, May 2025) "
        "to clear false exceptions; the rule program on the "
        f"same text lets through {money(rp['missed_usd_per_form'])} and costs "
        f"{rp['review_hours_per_form']:.3f} reviewer-hours per form "
        f"({money(rp['review_usd_per_form'])}). These are synthetic injection "
        "magnitudes, not measured real-world losses."
    )
    block = status.current_block(README)
    assert sentence in block

    # Negative control: moving one dollar figure by one dollar must make the
    # rendered block differ, so this cannot pass on prose copied by hand.
    m = re.search(r"\$([\d,]+\.\d{2})", sentence)
    moved = money(float(m.group(1).replace(",", "")) + 1)
    mutated_sentence = sentence[:m.start()] + moved + sentence[m.end():]
    assert mutated_sentence not in block
    mutated_block = block.replace(sentence, mutated_sentence, 1)
    assert mutated_block != status.render()


def test_priced_status_tables_have_required_columns():
    """Issue #21's priced tables expose both false-alarm cost units."""
    header = (
        "| Predictor | file | n | missed $/form | unwaived exposure $/form | "
        "false exceptions/form | review h/form | review $/form | held clean | passed FLAG |"
    )
    block = status.current_block(README)
    assert block.count(header) == 2


def test_readme_makes_no_unsupported_headline_claim():
    low = README.lower()
    for phrase in status.BANNED:
        assert phrase not in low, phrase
    assert "P0 scaffold (current)" not in README


def test_curriculum_readme_does_not_overclaim():
    text = (ROOT / "curriculum" / "README.md").read_text().lower()
    assert "wins every metric" not in text


def _json(name):
    import json
    return json.loads((ROOT / "docs" / name).read_text())


def test_dataset_card_and_benchmark_report_quote_the_result_files():
    """Hand-written sentences outside the generated block: each figure they
    quote is rebuilt here from the file it came from."""
    fl, pa, ca = (_json("FLOORS.json"), _json("PATH_A_PAIRED.json"),
                  _json("CONTAMINATION_AUDIT.json"))
    v01 = _json("artifacts/FLOORS.v0.1.json")
    card = (ROOT / "docs" / "DATASET_CARD.md").read_text()
    bench = (ROOT / "docs" / "BENCHMARK.md").read_text()
    arms = ("handseeded", "ornith", "blended")

    assert " / ".join(f"{ca['clean'][a]['template_overlap']:.3f}"
                      for a in arms) in card
    assert " / ".join(f"{pa['arms'][a]['point']['verdict_accuracy']:.3f}"
                      for a in arms) in card
    d = pa["paired"]["blended_minus_handseeded"]
    for key in ("severity_weighted_recall", "precision"):
        want = (f"{d[key]['diff']:+.3f} [{d[key]['ci95'][0]:.3f}, "
                f"{d[key]['ci95'][1]:.3f}]")
        assert want in card, want
    g = v01["gold_figure_audit"]
    old = f"{g['rejecting_true_value']} of {g['monetary_gold_figures']}"
    assert old in card and old in bench
    assert f"{v01['floors']['cent_exact']['corrected_figure_exact_match']:.3f}" in bench
    fa = fl["floors"]["flag_all"]
    for want in (f"precision {fa['precision']:.3f}",
                 f"{fa['false_positives_per_task']:.2f} FP/task",
                 f"verdict accuracy {fa['verdict_accuracy']:.3f}"):
        assert want in bench, want


def test_v01_evidence_is_the_same_benchmark():
    """The frozen v0.1 floors were measured on the same tasks: only the gold
    strings moved between v0.1 and v0.2."""
    fl, v01 = _json("FLOORS.json"), _json("artifacts/FLOORS.v0.1.json")
    assert fl["benchmark"] == v01["benchmark"]
    assert v01["gold_figure_audit"]["rejecting_true_value"] > 0
    assert fl["gold_figure_audit"]["rejecting_true_value"] == 0
    # Every row of the frozen v0.1 file is still present and still compared.
    # The only rows v0.2 has beyond it are the cue floors added on 2026-12-02
    # (docs/DECISIONS.md R8), which the frozen file cannot contain.
    from plumb_eval.floors import CUE_FLOORS
    assert set(fl["floors"]) - set(v01["floors"]) == set(CUE_FLOORS)
    assert set(v01["floors"]) <= set(fl["floors"])
    # Scorer 2 (docs/DECISIONS.md R13) counts a repeated type as a false
    # positive. The frozen v0.1 file was scored by scorer 1; the one row
    # that repeats types is allowed to differ, in the stated direction only.
    scorer2 = {("oracle_rounded", "precision"): -1,
               ("oracle_rounded", "false_positives_per_task"): +1}
    for name in v01["floors"]:
        for k, v in fl["floors"][name].items():
            if (name, k) in scorer2:
                assert (v - v01["floors"][name][k]) * scorer2[(name, k)] > 0
            elif k != "corrected_figure_exact_match":
                assert v == v01["floors"][name][k], (name, k)


# --- prose outside the README block: blog and model cards (R7) -------------

DOCS = ROOT / "docs"
CARDS = {a: (DOCS / f"MODEL_CARD_{a}.md").read_text()
         for a in ("handseeded", "ornith", "blended")}
BLOG = (DOCS / "blog-ornith-curriculum.md").read_text()


def _d(x):
    return f"{x['diff']:+.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"


def _path_a_figures():
    pa = _json("PATH_A_PAIRED.json")
    arms = ("handseeded", "ornith", "blended")
    d = pa["paired"]["blended_minus_handseeded"]
    return pa, [
        " / ".join(f"{pa['arms'][a]['point']['verdict_accuracy']:.3f}" for a in arms),
        f"{pa['always_flag_floor']['verdict_accuracy']:.3f} for answering FLAG on every task",
        _d(d["severity_weighted_recall"]) + " on severity-weighted recall",
        _d(d["precision"]) + " on precision",
        _d(d["verdict_accuracy"]),
    ]


def test_prose_does_not_carry_withdrawn_claims():
    texts = {"blog": BLOG, "methodology": (DOCS / "methodology.md").read_text(),
             "README": README,
             "curriculum/README": (ROOT / "curriculum" / "README.md").read_text(),
             **{f"card:{a}": t for a, t in CARDS.items()}}
    for name, text in texts.items():
        for phrase in status.BANNED_PROSE:
            assert phrase not in text.lower(), (name, phrase)
    assert set(status.BANNED) <= set(status.BANNED_PROSE)


def test_banned_prose_gate_can_fail():
    """Negative control: the sentence the blog used to carry is caught."""
    old = ("The blend, the distribution-matched base plus the Ornith frontier "
           "tasks as a supplement, beats both parents on every row")
    assert any(p in old.lower() for p in status.BANNED_PROSE)


def test_blog_and_model_cards_quote_the_paired_file():
    pa, figures = _path_a_figures()
    assert pa["paired"]["blended_minus_handseeded"]["verdict_accuracy"]["ci95"][1] < 0
    lo, hi = pa["paired"]["blended_minus_handseeded"]["severity_weighted_recall"]["ci95"]
    assert lo < 0 < hi  # "not separated" is what the file says
    for name, text in {"blog": BLOG, **CARDS}.items():
        for want in figures:
            assert want in text, (name, want)


def test_model_card_tables_carry_verdict_accuracy_and_label_exact_as_v01():
    pa = _json("PATH_A_PAIRED.json")
    g = _json("artifacts/FLOORS.v0.1.json")["gold_figure_audit"]
    old = f"{g['rejecting_true_value']} of {g['monetary_gold_figures']}"
    for name, text in CARDS.items():
        assert "| verdict acc | exact (v0.1 gold) |" in text, name
        assert old in text and "benchmark v0.1 gold" in text, name
        for arm in ("handseeded", "ornith", "blended"):
            p = pa["arms"][arm]["point"]
            cells = (f"{p['precision']:.3f} [", f"| {p['verdict_accuracy']:.3f} |",
                     f"{p['corrected_figure_exact_match']:.3f}")
            assert any(all(c in line for c in cells)
                       for line in text.splitlines()), (name, arm)
    assert old in BLOG and "benchmark v0.1 gold" in BLOG


def test_blog_task_counts_come_from_the_committed_rows():
    counts = {}
    for arm in ("handseeded", "blended"):
        rows = _json(f"artifacts/path_a/eval-{arm}.rows.json")["rows"]
        flagged = [bool(r["parsed"] and r["emitted"] > 0) for r in rows]
        n_pass = sum(r["total"] == 0 for r in rows)
        counts[arm] = (
            n_pass, len(rows) - n_pass,
            sum(f for f, r in zip(flagged, rows, strict=False) if r["total"] == 0),
            sum(not f for f, r in zip(flagged, rows, strict=False) if r["total"] > 0))
    (n_pass, n_flag, hs_ff, hs_miss), (_, _, bl_ff, bl_miss) = \
        counts["handseeded"], counts["blended"]
    want = (f"fewer of the {n_pass} PASS tasks than hand-seeded "
            f"({bl_ff} against {hs_ff}) but emits nothing on more of the "
            f"{n_flag} tasks that carry an exception ({bl_miss} against {hs_miss})")
    assert want in BLOG
    assert bl_miss - hs_miss > hs_ff - bl_ff  # "the second effect is larger"


def test_contamination_audit_is_versioned_and_covers_positive_controls():
    """The committed audit is evidence for the current detector, not stale
    pre-R34/pre-R35/pre-R36 bytes, and its required evasion controls all fire."""
    import hashlib

    from plumb_forge import contamination as C
    ca = _json("CONTAMINATION_AUDIT.json")
    assert ca["artifact_schema"] == "plumb.contamination_audit/2"
    prov = ca["provenance"]
    assert prov["detector_version"] == C.DETECTOR_VERSION
    assert prov["generated_from_commit"]
    assert prov["detector_module_sha256"] == hashlib.sha256(
        (ROOT / "forge/src/plumb_forge/contamination.py").read_bytes()).hexdigest()
    assert prov["audit_script_sha256"] == hashlib.sha256(
        (ROOT / "forge/scripts/contamination_audit.py").read_bytes()).hexdigest()

    cov = ca["positive_control_coverage"]
    for required in ("reorder_rename", "sorted_vector_crossover",
                     "zero_value_padding_subset", "copied_noise_subset",
                     "tolerance_boundary", "zero_row_replacement_subset"):
        assert cov[required], required
        for key in cov[required]:
            row = ca["planted"][key]
            assert row["near_duplicates_caught"] == row["n"] == 50
    crossover = ca["planted"][cov["sorted_vector_crossover"][0]]
    assert crossover["legacy_sorted_vector_caught"] == 0
    for mode in ("zero_value_padding_subset", "copied_noise_subset",
                 "tolerance_boundary", "zero_row_replacement_subset"):
        row = ca["planted"][cov[mode][0]]
        assert row["oracle_valid_pass"] == row["n"] == 50
    replacement = ca["planted"][cov["zero_row_replacement_subset"][0]]
    assert replacement["oracle_valid_source_pass"] == replacement["n"] == 50
