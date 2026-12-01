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
    for name, m in fl["floors"].items():
        for k, v in m.items():
            if k != "corrected_figure_exact_match":
                assert v == v01["floors"][name][k], (name, k)
