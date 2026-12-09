import io
from decimal import Decimal

import pytest
from PIL import Image, ImageDraw

from plumb_forge.v08_scan_gate import (
    FIXTURES,
    PAGE_HEIGHT,
    PAGE_WIDTH,
    DecodedPage,
    decode_document,
    decode_page,
    expected_document,
    fixture_roundtrip,
    manifold_violations,
    raw_sha256,
    render_fixture,
)


def test_fixed_manifold_is_small_and_covers_declared_variants():
    assert len(FIXTURES) == 8
    assert manifold_violations() == []
    assert {f.layout.section_order for f in FIXTURES} == {"summary-lines", "lines-summary"}
    assert {f.layout.font_size for f in FIXTURES} == {16, 20}
    assert {f.layout.ruled for f in FIXTURES} == {False, True}
    assert {f.layout.header_bold for f in FIXTURES} == {False, True}
    assert len({f.layout.line_pitch for f in FIXTURES}) > 1
    assert len({f.layout.summary_x_offset for f in FIXTURES}) > 1
    assert len({f.layout.line_c_col for f in FIXTURES}) > 1


def test_renderer_is_deterministic_in_pinned_environment():
    first = render_fixture(FIXTURES[0])
    second = render_fixture(FIXTURES[0])
    assert first == second
    assert raw_sha256(first) == raw_sha256(second)


def test_decoder_uses_png_bytes_and_returns_decimal_values():
    fixture = FIXTURES[0]
    decoded = decode_document(render_fixture(fixture))
    assert decoded == expected_document(fixture)
    assert decoded is not None
    summary = next(section for section in decoded.sections if section.title == "SUMMARY")
    amounts = [row.amount for row in summary.rows if hasattr(row, "amount")]
    assert amounts
    assert all(type(x) is Decimal for x in amounts)


@pytest.mark.parametrize("fixture", FIXTURES, ids=[f.name for f in FIXTURES])
def test_exact_structured_roundtrip_fixed_fixtures(fixture):
    assert fixture_roundtrip(fixture)


def test_all_fixed_fixtures_roundtrip_terminal_gate_boolean():
    assert all(fixture_roundtrip(fixture) for fixture in FIXTURES)


def test_missing_parse_is_a_miss_not_a_repair():
    blank = Image.new("L", (PAGE_WIDTH, PAGE_HEIGHT), 255)
    buf = io.BytesIO()
    blank.save(buf, format="PNG")
    assert decode_page(buf.getvalue()) is None
    assert decode_document(buf.getvalue()) is None


def test_pixel_damage_negative_control_does_not_roundtrip():
    fixture = FIXTURES[0]
    img = Image.open(io.BytesIO(render_fixture(fixture))).convert("L")
    draw = ImageDraw.Draw(img)
    # Damage the first summary amount without changing layout metadata or bytes embedded elsewhere.
    draw.rectangle((90, 30, 140, 58), fill=255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    assert decode_document(buf.getvalue()) != expected_document(fixture)


def test_wrong_page_geometry_is_outside_manifold_miss():
    img = Image.new("L", (PAGE_WIDTH - 1, PAGE_HEIGHT), 255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    assert decode_document(buf.getvalue()) is None


def test_decode_page_reports_finite_manifold_search_diagnostics():
    page = decode_page(render_fixture(FIXTURES[2]))
    assert isinstance(page, DecodedPage)
    assert page is not None
    assert page.font_size in {16, 20}
    assert page.line_pitch > 0
    assert page.pitch_cost >= 0
    assert 0.0 <= page.mean_template_score <= 1.0
