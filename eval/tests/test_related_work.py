from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "RELATED_WORK.md"
README = ROOT / "README.md"

REQUIRED_DIMENSIONS = [
    "Task domain",
    "Input modality",
    "Oracle/gold construction",
    "Cheap floors/ceilings",
    "Shortcut or partial-input controls",
    "Contamination controls",
    "Nuisance robustness",
    "External validation",
    "Substantive model evidence",
]

REQUIRED_FAMILIES = [
    "document understanding/VQA",
    "forms/receipt extraction",
    "OCR robustness",
    "verifier-as-oracle/programmatic checking",
    "benchmark shortcut/partial input",
    "benchmark position bias",
    "benchmark contamination/leakage",
    "construct validity",
    "representative benchmark design",
    "decision-curve/utility measurement",
]


def test_related_work_is_linked_outside_generated_status_block() -> None:
    readme = README.read_text()
    begin = readme.index("<!-- status:begin")
    end = readme.index("<!-- status:end -->") + len("<!-- status:end -->")
    outside = readme[:begin] + readme[end:]
    assert "docs/RELATED_WORK.md" in outside
    assert "## Related work" in outside


def comparison_rows(text: str) -> list[str]:
    section = text.split("## Comparison dimensions", 1)[1].split("## What follows for plumb", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    assert lines, "comparison table is missing"
    header = lines[0]
    rows = [line for line in lines[1:] if not re.fullmatch(r"\|[-| ]+\|", line)]
    return [header, *rows]


def source_ledger(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"- \[(S\d+)\] ", line)
        if match:
            entries[match.group(1)] = line
    return entries


def test_comparison_table_covers_required_dimensions_and_families() -> None:
    text = DOC.read_text()
    lines = comparison_rows(text)
    header = lines[0]
    for dimension in REQUIRED_DIMENSIONS:
        assert dimension in header

    rows = lines[1:]
    assert len(rows) >= len(REQUIRED_FAMILIES) + 1
    first_cells = [row.split("|")[1].strip() for row in rows]
    for family in REQUIRED_FAMILIES:
        assert any(family in cell for cell in first_cells), family
    assert any("plumb current positioning" in row for row in rows)


def test_every_comparison_row_carries_a_source_or_internal_status() -> None:
    rows = comparison_rows(DOC.read_text())[1:]
    for row in rows:
        if "plumb current positioning" in row:
            assert "internal:" in row
            assert "../README.md" in row
            assert "../CONTRACTS.md" in row
        else:
            assert re.search(r"\[S\d+\]", row), row


def test_every_source_citation_has_opened_primary_source_status() -> None:
    text = DOC.read_text()
    entries = source_ledger(text)
    assert entries, "source ledger is missing"
    citations = set(re.findall(r"\[(S\d+)\]", text))
    assert citations == set(entries), (sorted(citations), sorted(entries))
    for key, line in entries.items():
        assert "Status: full text opened" in line, key
        assert "<https://" in line, key
        assert "abstract-only" not in line.lower(), key


def test_no_novelty_superlatives_in_positioning_prose() -> None:
    text = DOC.read_text()
    without_ledger = text.split("## Source ledger", 1)[0].lower()
    forbidden = [
        "the first",
        "first benchmark",
        "first to",
        "largest",
        "most comprehensive",
        "state-of-the-art",
        "unprecedented",
        "unique combination",
        "no prior work",
    ]
    for phrase in forbidden:
        assert phrase not in without_ledger, phrase


def test_implication_bullets_are_source_backed() -> None:
    text = DOC.read_text()
    section = text.split("## What follows for plumb", 1)[1].split("## Source ledger", 1)[0]
    bullets = [line for line in section.splitlines() if line.startswith("- ")]
    assert bullets
    for bullet in bullets:
        assert re.search(r"\[S\d+\]", bullet), bullet
