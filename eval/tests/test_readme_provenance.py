from __future__ import annotations

import json
import re
from pathlib import Path

from plumb_eval.provenance import resolve_json_pointer

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
NUMBERS = ROOT / "docs" / "README_NUMBERS.json"
NUM = re.compile(r"(?<![\w.])-?\d[\d,]*\.?\d*(?![\w.])")


def _strip_code_and_links(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)  # badges and image dimensions are presentation HTML
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)
    text = re.sub(r"(?m)^\s*\d+\.\s+", " ", text)
    return text


def _parse(x: str):
    return float(x.replace(",", "").rstrip("."))


def _resolve(artifact: str, pointer: str):
    obj = json.loads((ROOT / artifact).read_text())
    return resolve_json_pointer(obj, pointer)


def test_every_artifact_backed_number_pointer_resolves_to_a_number():
    for entry in json.loads(NUMBERS.read_text())["numbers"]:
        if "artifact" not in entry:
            continue
        value = _resolve(entry["artifact"], entry["pointer"])
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (entry, value)


def test_every_readme_number_outside_the_block_is_traced():
    text = README.read_text()
    start = text.index("<!-- status:begin")
    end = text.index("<!-- status:end")
    outside = text[:start] + text[end:]
    mapped = json.loads(NUMBERS.read_text())["numbers"]
    found = set(NUM.findall(_strip_code_and_links(outside)))
    missing = []
    for n in sorted(found):
        entry = next((m for m in mapped if m["text"] == n), None)
        if entry is None:
            missing.append(n)
            continue
        if "artifact" in entry:
            got = _resolve(entry["artifact"], entry["pointer"])
            # Prose may round a long artifact value to the printed precision.
            places = len(n.rstrip(".").partition(".")[2])
            assert round(float(got), places) == float(_parse(n)), (n, entry, got)
    assert not missing, f"untraced numbers {missing}"
