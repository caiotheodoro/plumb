import io
from decimal import Decimal

import pytest
from PIL import Image, ImageDraw

import plumb_forge.v08_scan_gate as gate


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_fixed_manifold_is_small_and_marks_selection_vs_heldout():
    dev, held = gate.DEVELOPMENT_FIXTURES, gate.HELDOUT_FIXTURES
    assert (len(dev), len(held), len(gate.FIXTURES)) == (8, 4, 12)
    assert gate.FIXTURES == dev + held
    assert not {f.name for f in dev} & {f.name for f in held}
    assert gate.manifold_violations() == []
    assert {f.layout.section_order for f in held} == {"summary-lines", "lines-summary"}
    assert {f.layout.font_size for f in held} == {16, 20}
    assert {f.layout.ruled for f in held} == {False, True}
    assert {f.layout.header_bold for f in held} == {False, True}
    assert len({f.layout.line_pitch for f in gate.FIXTURES}) > 1
    assert len({f.layout.summary_x_offset for f in gate.FIXTURES}) > 1
    assert len({f.layout.line_c_col for f in gate.FIXTURES}) > 1


def test_renderer_is_deterministic_in_pinned_environment():
    first = gate.render_fixture(gate.DEVELOPMENT_FIXTURES[0])
    second = gate.render_fixture(gate.DEVELOPMENT_FIXTURES[0])
    assert first == second
    assert gate.raw_sha256(first) == gate.raw_sha256(second)


def test_decoder_uses_png_bytes_and_returns_decimal_values():
    fixture = gate.DEVELOPMENT_FIXTURES[0]
    decoded = gate.decode_document(gate.render_fixture(fixture))
    assert decoded == gate.expected_document(fixture)
    assert decoded is not None
    summary = next(section for section in decoded.sections if section.title == "SUMMARY")
    amounts = [row.amount for row in summary.rows if hasattr(row, "amount")]
    assert amounts and all(type(x) is Decimal for x in amounts)


@pytest.mark.parametrize("fixture", gate.DEVELOPMENT_FIXTURES, ids=[f.name for f in gate.DEVELOPMENT_FIXTURES])
def test_development_selection_fixtures_roundtrip_but_are_not_terminal(fixture):
    assert gate.fixture_roundtrip(fixture)


@pytest.mark.parametrize("fixture", gate.HELDOUT_FIXTURES, ids=[f.name for f in gate.HELDOUT_FIXTURES])
def test_heldout_terminal_fixture_exact_structured_roundtrip(fixture):
    assert gate.fixture_roundtrip(fixture)


def test_missing_parse_and_wrong_geometry_are_misses_not_repairs():
    blank = _png_bytes(Image.new("L", (gate.PAGE_WIDTH, gate.PAGE_HEIGHT), 255))
    wrong = _png_bytes(Image.new("L", (gate.PAGE_WIDTH - 1, gate.PAGE_HEIGHT), 255))
    assert gate.decode_page(blank) is None
    assert gate.decode_document(blank) is None
    assert gate.decode_document(wrong) is None
    assert gate.parse_text_lines(("SUMMARY", "not a numeric row")) is None


def test_pixel_damage_negative_control_does_not_roundtrip():
    fixture = gate.DEVELOPMENT_FIXTURES[0]
    img = Image.open(io.BytesIO(gate.render_fixture(fixture))).convert("L")
    draw = ImageDraw.Draw(img)
    # Damage the first summary amount without changing layout metadata or bytes embedded elsewhere.
    draw.rectangle((90, 30, 140, 58), fill=255)
    assert gate.decode_document(_png_bytes(img)) != gate.expected_document(fixture)


def test_decode_page_reports_finite_manifold_search_diagnostics():
    page = gate.decode_page(gate.render_fixture(gate.DEVELOPMENT_FIXTURES[2]))
    assert isinstance(page, gate.DecodedPage)
    assert page is not None
    assert page.font_size in {16, 20}
    assert page.line_pitch > 0
    assert page.pitch_cost >= 0
    assert 0.0 <= page.mean_template_score <= 1.0
