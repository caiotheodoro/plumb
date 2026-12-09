"""Parser contract: hardened balanced-brace extraction + verdict validation."""

from plumb_model.schema import SYSTEM_PROMPT, ExceptionOut, VerdictOut, parse


def test_parse_empty_is_none():
    assert parse("") is None
    assert parse(None) is None


def test_parse_valid_verdict_json():
    out = parse('{"verdict": "PASS", "exceptions": []}')
    assert isinstance(out, VerdictOut)
    assert out.verdict == "PASS"
    assert out.exceptions == []


def test_parse_prose_wrapped_json():
    raw = 'Here is my review:\n{"verdict": "FLAG", "exceptions": []}\nDone.'
    out = parse(raw)
    assert isinstance(out, VerdictOut)
    assert out.verdict == "FLAG"


def test_parse_trailing_prose_with_braces_does_not_overcapture():
    raw = ('{"verdict": "FLAG", "exceptions": []}'
           ' trailing note {see above} done')
    out = parse(raw)
    assert isinstance(out, VerdictOut)
    assert out.verdict == "FLAG"


def test_parse_code_fences():
    raw = '```json\n{"verdict": "PASS", "exceptions": []}\n```'
    out = parse(raw)
    assert isinstance(out, VerdictOut)
    assert out.verdict == "PASS"


def test_parse_nested_braces_and_string_braces():
    raw = ('{"verdict": "FLAG", "exceptions": [{"type": "OVERPAYMENT", '
           '"severity": "HIGH", "observed": "cum {1,100} vs {1,000}"}]}')
    out = parse(raw)
    assert isinstance(out, VerdictOut)
    assert out.verdict == "FLAG"
    assert len(out.exceptions) == 1
    assert out.exceptions[0].type == "OVERPAYMENT"


def test_parse_recovers_json_after_unbalanced_prose_braces():
    raw = 'Note {see {ref}} then {"verdict": "FLAG", "exceptions": []}'
    out = parse(raw)
    assert isinstance(out, VerdictOut)
    assert out.verdict == "FLAG"


def test_parse_garbage_is_none():
    assert parse("not json") is None
    assert parse("{not valid") is None
    assert parse("garbage with { unclosed brace") is None


def test_parse_rejects_non_pass_flag_verdict():
    assert parse('{"verdict": "ACCEPT", "exceptions": []}') is None


def test_parse_full_exception_round_trip():
    raw = ('{"verdict": "FLAG", "exceptions": [{"type": "RETAINAGE_ERROR", '
           '"severity": "MEDIUM", "line": "G702 (4)", "observed": "x", '
           '"corrected": "y", "citation": "G702 / 10% retainage", '
           '"correction": "restate"}]}')
    out = parse(raw)
    assert isinstance(out, VerdictOut)
    exc = out.exceptions[0]
    assert isinstance(exc, ExceptionOut)
    assert exc.citation == "G702 / 10% retainage"


def test_system_prompt_mentions_contract():
    assert "G702/G703" in SYSTEM_PROMPT
    assert '"verdict"' in SYSTEM_PROMPT
