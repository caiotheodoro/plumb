from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import hub_check  # noqa: E402


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_validate_manifest_accepts_fixture_and_matches_local_files(tmp_path):
    payload = b"fixture card\n"
    source = tmp_path / "card.md"
    source.write_bytes(payload)
    local_root = tmp_path / "downloads"
    local = local_root / "model" / "owner__model" / "README.md"
    local.parent.mkdir(parents=True)
    local.write_bytes(payload)
    manifest = {
        "schema": "plumb.hub/1",
        "objects": [
            {
                "repo": "owner/model",
                "type": "model",
                "path": "README.md",
                "revision": "1234567890abcdef",
                "sha256": _sha(payload),
                "source": "card.md",
            }
        ],
    }
    assert hub_check.validate_manifest(manifest, base=tmp_path) == []
    assert hub_check.check_local_objects(manifest, local_root) == []


def test_validate_manifest_rejects_source_drift(tmp_path):
    source = tmp_path / "card.md"
    source.write_text("drifted")
    manifest = {
        "schema": "plumb.hub/1",
        "objects": [
            {
                "repo": "owner/model",
                "type": "model",
                "path": "README.md",
                "revision": "1234567890abcdef",
                "sha256": "0" * 64,
                "source": "card.md",
            }
        ],
    }
    errors = hub_check.validate_manifest(manifest, base=tmp_path)
    assert any("sha256 differs" in e for e in errors)


def test_validate_manifest_requires_real_provenance(tmp_path):
    manifest = {
        "schema": "plumb.hub/1",
        "objects": [
            {
                "repo": "owner/model",
                "type": "model",
                "path": "README.md",
                "revision": "1234567890abcdef",
                "sha256": "0" * 64,
            }
        ],
    }
    errors = hub_check.validate_manifest(manifest, base=tmp_path)
    assert any("source or generated_by" in e for e in errors)


def test_hub_check_fails_closed_when_real_manifest_absent(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "hub_check.py"), "--manifest", str(tmp_path / "HUB.json")],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "must not be invented" in proc.stderr


def test_publish_fails_closed_without_token_or_yes(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"schema": "plumb.hub_publish_plan/1", "uploads": []}))
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "hub_publish.py"), "--plan", str(plan)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "HF_TOKEN is absent" in proc.stderr
