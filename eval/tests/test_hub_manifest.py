from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import hub_check  # noqa: E402
import hub_publish  # noqa: E402

VALID_REVISION = "a" * 40
VALID_SHA256 = "b" * 64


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
                "revision": VALID_REVISION,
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
                "revision": VALID_REVISION,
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
                "revision": VALID_REVISION,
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


@pytest.mark.parametrize("revision", ["main-branch", "refs/pr/1", "abc123", "A" * 40, "g" * 40])
def test_validate_manifest_rejects_mutable_or_noncommit_revisions(tmp_path, revision):
    manifest = {
        "schema": "plumb.hub/1",
        "objects": [
            {
                "repo": "owner/model",
                "type": "model",
                "path": "README.md",
                "revision": revision,
                "sha256": VALID_SHA256,
                "generated_by": "offline negative control",
            }
        ],
    }
    errors = hub_check.validate_manifest(manifest, base=tmp_path)
    assert any("full lowercase hex commit sha" in e for e in errors)


@pytest.mark.parametrize("sha256", ["z" * 64, "A" * 64, "0" * 63, "0" * 65])
def test_validate_manifest_rejects_non_lowercase_hex_sha256(tmp_path, sha256):
    manifest = {
        "schema": "plumb.hub/1",
        "objects": [
            {
                "repo": "owner/model",
                "type": "model",
                "path": "README.md",
                "revision": VALID_REVISION,
                "sha256": sha256,
                "generated_by": "offline negative control",
            }
        ],
    }
    errors = hub_check.validate_manifest(manifest, base=tmp_path)
    assert any("64 lowercase hex characters" in e for e in errors)


def test_upload_commit_oid_accepts_locked_commitinfo_shape():
    assert hub_publish.upload_commit_oid(SimpleNamespace(oid=VALID_REVISION)) == VALID_REVISION


@pytest.mark.parametrize(
    "info",
    [
        SimpleNamespace(oid="main"),
        SimpleNamespace(oid="A" * 40),
        SimpleNamespace(),
        "https://huggingface.co/owner/model/commit/" + VALID_REVISION,
    ],
)
def test_upload_commit_oid_fails_closed_without_exact_oid(info):
    with pytest.raises(ValueError, match="full lowercase hex commit oid"):
        hub_publish.upload_commit_oid(info)


def _uv_stub(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "uv-args.txt"
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        "for arg in \"$@\"; do printf '%s\\n' \"$arg\" >> \"$UV_ARGS_LOG\"; done\n"
        "exit 0\n"
    )
    uv.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["UV_ARGS_LOG"] = str(log)
    return log, uv, env


def test_make_hub_publish_exact_invocation_supplies_plan_and_yes_offline(tmp_path):
    log, _uv, env = _uv_stub(tmp_path)
    rel_plan = "tmp/hub-plan-test.json"
    proc = subprocess.run(
        ["make", "hub-publish", f"PLAN={rel_plan}", "YES=1"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    expected_plan = os.path.abspath(ROOT / rel_plan)
    assert log.read_text().splitlines() == [
        "run",
        "--extra",
        "ml",
        "python",
        "../scripts/hub_publish.py",
        "--plan",
        expected_plan,
        "--yes",
    ]


def test_make_hub_publish_refuses_without_plan_or_yes_offline(tmp_path):
    log, _uv, env = _uv_stub(tmp_path)
    no_plan = subprocess.run(
        ["make", "hub-publish", "YES=1"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert no_plan.returncode == 2
    assert "set PLAN=path/to/plan.json" in no_plan.stdout

    no_yes = subprocess.run(
        ["make", "hub-publish", "PLAN=tmp/hub-plan-test.json"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert no_yes.returncode == 2
    assert "set YES=1" in no_yes.stdout
    assert not log.exists()
