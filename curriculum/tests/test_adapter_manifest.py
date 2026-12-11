"""Pinned public adapter metadata is complete, immutable, and non-measurement."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "artifacts" / "adapters" / "MANIFEST.json"


def test_path_a_adapter_manifest_pins_real_immutable_metadata():
    doc = json.loads(MANIFEST.read_text())
    assert doc["measurement"] is False
    assert {a["arm"] for a in doc["adapters"]} == {"handseeded", "ornith", "blended"}
    for adapter in doc["adapters"]:
        assert adapter["hub_repo"].startswith("caiotheodoro/plumb-")
        assert len(adapter["revision"]) == 40
        int(adapter["revision"], 16)
        weights = adapter["weight_files"]
        assert [w["path"] for w in weights] == ["adapters.safetensors"]
        assert len(weights[0]["sha256"]) == 64
        int(weights[0]["sha256"], 16)
        assert weights[0]["size_bytes"] > 0


def test_round3_adapter_blocker_is_exact_and_not_a_pin():
    doc = json.loads(MANIFEST.read_text())
    unresolved = {x["arm"]: x["exact_blocker"] for x in doc["unresolved"]}
    assert "7b_extract_round3" in unresolved
    assert "No public Hugging Face model repository" in unresolved["7b_extract_round3"]
    assert "no Hub repo, immutable revision, or weight sha256" in unresolved["7b_extract_round3"]
    assert "owner-approved Apple-silicon MLX execution" in doc["rescore_blocker"]
