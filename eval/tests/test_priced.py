from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
from plumb_forge.priced import misstatement_usd
from plumb_forge.schema import ExceptionType as T

from plumb_eval.gap import benchmark_pair, committed_digests

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "docs" / "PRICED.json"


@pytest.fixture(scope="module")
def priced():
    if not ART.exists():
        pytest.skip("docs/PRICED.json has not been generated in this checkout")
    return json.loads(ART.read_text())


def test_oracle_prices_zero(priced):
    row = priced["rows"]["v0.2"]["oracle"]
    assert row["missed_usd_per_form"] == 0
    assert row["review_hours_per_form"] == 0


def test_always_pass_misses_the_whole_misstatement(priced):
    tasks, _ = benchmark_pair(ROOT / "forge" / "data", expect=committed_digests())
    total = Decimal("0")
    for t in tasks:
        for e in t.expected.exceptions:
            if e.type is not T.WAIVER_MISSING:
                total += misstatement_usd(t, e)
    expect = float(total / len(tasks))
    got = priced["rows"]["v0.2"]["always_pass"]["missed_usd_per_form"]
    assert got == pytest.approx(expect, abs=0.01)
    assert priced["rows"]["v0.2"]["always_pass"]["review_hours_per_form"] == 0


def test_flag_all_review_cost(priced):
    floors = json.loads((ROOT / "docs" / "FLOORS.json").read_text())
    fp = floors["floors"]["flag_all"]["false_positives_per_task"]
    row = priced["rows"]["v0.2"]["flag_all"]
    assert row["review_hours_per_form"] == pytest.approx(fp * 15 / 60)


def test_inputs_are_labelled(priced):
    for value in priced["inputs"].values():
        assert value["status"] in {"sourced", "assumed"}
        if value["status"] == "sourced":
            assert value["url"] and value["accessed"]
    # R39 re-verified both wage inputs; the provenance string must preserve the
    # access-path limitation instead of claiming a direct browser render.
    for key in ("reviewer_wage_usd_per_hour", "reviewer_wage_sensitivity_usd_per_hour"):
        assert priced["inputs"][key]["status"] == "sourced"
        assert priced["inputs"][key]["provenance"] == "bls_ooh_page_observed_via_read_only_text_mirror"
        assert priced["inputs"][key]["accessed"] == "2026-12-10"
        assert "r.jina.ai" in priced["inputs"][key]["note"]
        assert "HTTP 403" in priced["inputs"][key]["note"]


def test_not_priceable_rows_have_reasons(priced):
    assert priced["not_priceable"]["path_a"]
    assert priced["not_priceable"]["7b_extract"]


def test_hold_and_pass_rates_are_conditional_shares(priced):
    rows = priced["rows"]["v0.2"]
    assert rows["flag_all"]["held_clean_rate"] == pytest.approx(1.0)
    assert rows["flag_all"]["passed_flag_rate"] == pytest.approx(0.0)
    assert rows["always_pass"]["passed_flag_rate"] == pytest.approx(1.0)
    assert rows["always_pass"]["held_clean_rate"] == pytest.approx(0.0)


def test_review_cost_sensitivities_are_linear(priced):
    row = priced["rows"]["v0.2"]["flag_all"]
    base = row["review_hours_per_form"]
    assert row["sensitivity"]["minutes_5"]["review_hours_per_form"] == pytest.approx(base / 3)
    assert row["sensitivity"]["minutes_30"]["review_hours_per_form"] == pytest.approx(base * 2)
    assert row["sensitivity"]["wage_40_23_at_primary_minutes"]["review_usd_per_form"] == pytest.approx(base * 40.23)
