"""Adversarial regression tests for the v0.7 prefreeze authentication boundary.

All fixtures are tiny synthetic objects in tmpdirs. They execute no training,
inference, AWS action, measurement, or real freeze/tag creation in this repo.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest
from plumb_forge.generate import benchmark_tasks

from plumb_eval import v07

ROOT = Path(__file__).resolve().parents[2]


def _valid_freeze_payload() -> dict:
    payload = v07.draft_freeze_payload()
    payload["created_at_utc"] = "2026-12-11T00:00:00+00:00"
    payload["code_commit"] = "0" * 40
    payload["code_tree_sha256"] = "1" * 64
    payload["resource_caps"]["instance_hours_cap"] = 1
    payload["power_assumptions"]["pilot_readings"].update({
        "sha256": "2" * 64,
        "parse_rate": 1.0,
        "across_seed_sd_verdict_accuracy": 0.0,
        "tasks_per_second": 1.0,
    })
    assert v07.validate_freeze_payload(payload) == []
    return payload


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, (args, proc.stdout, proc.stderr)
    return proc.stdout.strip()


def _tagged_freeze_repo(tmp_path: Path):
    origin = tmp_path / "origin.git"
    repo = tmp_path / "repo"
    origin.mkdir()
    repo.mkdir()
    _git(origin, "init", "--bare")
    _git(repo, "init")
    _git(repo, "config", "user.email", "fixture@example.invalid")
    _git(repo, "config", "user.name", "fixture")
    _git(repo, "remote", "add", "origin", str(origin))
    freeze_bytes = (json.dumps(_valid_freeze_payload(), indent=2, sort_keys=True) + "\n").encode()
    freeze_path = repo / "artifacts" / "v07" / "freeze.json"
    freeze_path.parent.mkdir(parents=True)
    freeze_path.write_bytes(freeze_bytes)
    _git(repo, "add", "artifacts/v07/freeze.json")
    _git(repo, "commit", "-m", "fixture freeze")
    commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "-a", "v07-freeze", "-m", "fixture freeze")
    _git(repo, "push", "origin", "HEAD:main")
    _git(repo, "push", "origin", "refs/tags/v07-freeze")
    seeds = v07.seeds_for_commit(commit)
    seeds.update({
        "schema": v07.SEEDS_SCHEMA,
        "benchmark_version": "0.7",
        "tag": "v07-freeze",
        "seed_rule_sha256": v07.sha256_text(v07.SEED_RULE_TEXT),
        "files": {},
    })
    return repo, commit, json.loads(freeze_bytes), seeds, freeze_bytes


def test_handwritten_seeds_are_rejected_and_tag_derived_seeds_accepted(tmp_path):
    repo, commit, freeze, seeds, freeze_bytes = _tagged_freeze_repo(tmp_path)
    assert v07.authenticate_seed_artifact(freeze, seeds, repo, freeze_bytes=freeze_bytes) == commit

    handwritten = json.loads(json.dumps(seeds))
    handwritten["eval"][0]["main"] = 100000
    handwritten["eval"][0]["position"] = 200000
    handwritten["eval"][0]["cue"] = 300000
    with pytest.raises(ValueError, match="do not re-derive"):
        v07.authenticate_seed_artifact(freeze, handwritten, repo, freeze_bytes=freeze_bytes)

    wrong_commit = json.loads(json.dumps(seeds))
    wrong_commit["commit"] = "0" * 40
    with pytest.raises(ValueError, match="verified pushed annotated tag target"):
        v07.authenticate_seed_artifact(freeze, wrong_commit, repo, freeze_bytes=freeze_bytes)




def test_downstream_loader_rejects_handwritten_seeds_before_data_floors_or_report(tmp_path, monkeypatch):
    repo, _commit, _freeze, seeds, freeze_bytes = _tagged_freeze_repo(tmp_path)
    spec = importlib.util.spec_from_file_location("v07_cli_script", ROOT / "eval" / "scripts" / "v07.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", repo)

    freeze_path = tmp_path / "freeze.json"
    seeds_path = tmp_path / "seeds.json"
    freeze_path.write_bytes(freeze_bytes)
    seeds_path.write_text(json.dumps(seeds))
    _freeze_obj, seed_obj = module._load_freeze_and_seeds(freeze_path, seeds_path)
    assert seed_obj["commit"] == seeds["commit"]

    handwritten = json.loads(json.dumps(seeds))
    handwritten["eval"][0]["main"] = 100000
    seeds_path.write_text(json.dumps(handwritten))
    with pytest.raises(ValueError, match="do not re-derive"):
        module._load_freeze_and_seeds(freeze_path, seeds_path)


def test_tag_object_comparison_is_exact_not_only_peeled_commit(tmp_path):
    repo, _commit, freeze, seeds, freeze_bytes = _tagged_freeze_repo(tmp_path)
    # A replacement local annotated tag can peel to the same commit, but it is
    # not the pushed tag object and must not authenticate provenance.
    _git(repo, "tag", "-d", "v07-freeze")
    _git(repo, "tag", "-a", "v07-freeze", "-m", "local replacement")
    with pytest.raises(ValueError, match="tag object"):
        v07.authenticate_seed_artifact(freeze, seeds, repo, freeze_bytes=freeze_bytes)


def test_impossible_pilot_values_and_missing_provenance_are_rejected():
    base = {
        "schema": "plumb.v07_pilot/1",
        "partition": "train",
        "seeds": dict(v07.PILOT_SEEDS),
        "training_seeds_completed": [0, 1, 2],
        "parse_rate": 1.0,
        "across_seed_sd_verdict_accuracy": 0.0,
        "tasks_per_second": 1.0,
        "provenance": {
            "instance_type": "g5.xlarge",
            "training_command": "train",
            "evaluation_command": "eval",
            "completed_at_utc": "2026-12-11T00:00:00+00:00",
        },
    }
    assert v07.validate_pilot_artifact(base) == []
    bad = dict(base, parse_rate=-0.1, across_seed_sd_verdict_accuracy=-1.0, tasks_per_second=-2.0)
    errors = v07.validate_pilot_artifact(bad)
    assert sum("outside its valid range" in e for e in errors) == 3
    bad = dict(base, parse_rate=1.1)
    assert any("parse_rate" in e for e in v07.validate_pilot_artifact(bad))
    bad = dict(base)
    bad.pop("provenance")
    assert any("provenance" in e for e in v07.validate_pilot_artifact(bad))

    freeze = _valid_freeze_payload()
    freeze["power_assumptions"]["pilot_readings"]["parse_rate"] = -0.1
    assert any("parse_rate" in e for e in v07.validate_freeze_payload(freeze))
    freeze = _valid_freeze_payload()
    freeze["power_assumptions"]["pilot_readings"]["across_seed_sd_verdict_accuracy"] = -1.0
    assert any("cannot be negative" in e for e in v07.validate_freeze_payload(freeze))
    freeze = _valid_freeze_payload()
    freeze["power_assumptions"]["pilot_readings"]["tasks_per_second"] = -1.0
    assert any("cannot be negative" in e for e in v07.validate_freeze_payload(freeze))


def _raw_bytes(tasks) -> bytes:
    return "".join(
        json.dumps({"task_id": t.task_id, "raw_completion": "[]"}, separators=(",", ":")) + "\n"
        for t in tasks
    ).encode()


def _write_tar(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:xz") as tf:
        for name, payload in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))


def test_row_without_archived_raw_completion_evidence_is_rejected(tmp_path):
    tasks = benchmark_tasks(991, 2, 992, cue_seed=993, cue_version="0.7", render_image=False)
    rows_root = tmp_path / "rows"
    arm_dir = rows_root / "text-hs-223"
    arm_dir.mkdir(parents=True)
    payload = _raw_bytes(tasks)
    row = {
        "schema": v07.ROWS_SCHEMA,
        "arm": "text-hs-223",
        "seed": 0,
        "benchmark_version": "0.7",
        "task_ids_sha256": v07.task_ids_sha256(tasks),
        "pred": [[], None],
        "raw_completions_file": "text-hs-223-seed0.raw.jsonl",
        "raw_completions_sha256": hashlib.sha256(payload).hexdigest(),
    }
    (arm_dir / "seed0.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="no raw-completion"):
        v07.authenticate_raw_evidence(rows_root, tasks)

    archive = tmp_path / "raw" / "evidence.tar.xz"
    _write_tar(archive, {"unrelated.raw.jsonl": payload})
    with pytest.raises(ValueError, match="exactly one required"):
        v07.authenticate_raw_evidence(rows_root, tasks)

    _write_tar(archive, {"text-hs-223-seed0.raw.jsonl": payload})
    v07.authenticate_raw_evidence(rows_root, tasks)

    tampered = payload.replace(b"[]", b"{}", 1)
    _write_tar(archive, {"text-hs-223-seed0.raw.jsonl": tampered})
    with pytest.raises(ValueError, match="does not match the archived bytes"):
        v07.authenticate_raw_evidence(rows_root, tasks)

    reordered = b"".join(reversed(payload.splitlines(keepends=True)))
    row["raw_completions_sha256"] = hashlib.sha256(reordered).hexdigest()
    (arm_dir / "seed0.json").write_text(json.dumps(row))
    _write_tar(archive, {"text-hs-223-seed0.raw.jsonl": reordered})
    with pytest.raises(ValueError, match="exactly match the authenticated evaluation tasks"):
        v07.authenticate_raw_evidence(rows_root, tasks)


def _tiny_generated_data(tmp_path: Path, eval_n=2, train_tab_n=8, train_text_n=4):
    commit = "0123456789abcdef0123456789abcdef01234567"
    seed_obj = v07.seeds_for_commit(commit)
    seed_obj.update({
        "schema": v07.SEEDS_SCHEMA,
        "benchmark_version": "0.7",
        "tag": "test-fixture",
        "seed_rule_sha256": v07.sha256_text(v07.SEED_RULE_TEXT),
        "files": {},
    })
    specs = benchmark_tasks(30000, 58, 30301, cue_seed=30401, cue_version="0.5", render_image=False)
    data_dir = tmp_path / "data"
    updated, _ = v07.generate_data(
        seed_obj, data_dir, specs, eval_n=eval_n, train_tab_n=train_tab_n,
        train_text_n=train_text_n, render_image=False,
    )
    return data_dir, updated


def test_train_file_authentication_rejects_wrong_train_or_eval_input(tmp_path):
    data_dir, seed_obj = _tiny_generated_data(tmp_path)
    seeds_path = tmp_path / "seeds.json"
    seeds_path.write_text(json.dumps(seed_obj))
    spec = importlib.util.spec_from_file_location(
        "trained_baseline_script", ROOT / "eval" / "scripts" / "trained_baseline.py",
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    train_path = data_dir / "train-tab.jsonl"
    eval_paths = [data_dir / f"eval-{i}.jsonl" for i in range(5)]
    train = module._load(train_path)
    eval_rows = [module._load(p) for p in eval_paths]
    auth = module._authenticate_v07_train_file_inputs(train_path, train, eval_paths, eval_rows, str(seeds_path))
    assert auth["train"]["sha256"] == seed_obj["files"]["train-tab.jsonl"]["sha256"]

    wrong_dir = tmp_path / "wrong"
    wrong_dir.mkdir()
    wrong_train = wrong_dir / "train-tab.jsonl"
    wrong_train.write_text(train_path.read_text() + "\n")
    with pytest.raises(SystemExit, match="not the authenticated post-freeze"):
        module._authenticate_v07_train_file_inputs(
            wrong_train, module._load(wrong_train), eval_paths, eval_rows, str(seeds_path),
        )
    with pytest.raises(SystemExit, match="canonical order"):
        module._authenticate_v07_train_file_inputs(
            train_path, train, list(reversed(eval_paths)), list(reversed(eval_rows)), str(seeds_path),
        )


def test_strict_row_validation_binds_eval_and_tabular_training_digests(tmp_path):
    data_dir, seed_obj = _tiny_generated_data(tmp_path)
    files = v07.load_data_files(data_dir, seed_obj)
    tasks = [t for i in range(5) for t in files[f"eval-{i}.jsonl"]]
    eval_records = [
        {
            "path": str(data_dir / f"eval-{i}.jsonl"),
            "sha256": seed_obj["files"][f"eval-{i}.jsonl"]["sha256"],
            "n": 2,
        }
        for i in range(5)
    ]
    row = {
        "schema": v07.ROWS_SCHEMA,
        "arm": "tab-nopos",
        "seed": 0,
        "benchmark_version": "0.7",
        "task_ids_sha256": v07.task_ids_sha256(tasks),
        "pred": [[] for _ in tasks],
        "raw_completions_file": "tab-nopos-seed0.raw.jsonl",
        "raw_completions_sha256": "0" * 64,
        "eval_files": eval_records,
        "training": {
            "arch": "nopos",
            "train_file": "train-tab.jsonl",
            "train_file_sha256": seed_obj["files"]["train-tab.jsonl"]["sha256"],
            "seeds_sha256": "3" * 64,
        },
    }
    assert v07.validate_run_row(row, arm="tab-nopos", seed=0, tasks=tasks, file_meta=seed_obj["files"]) == []
    bad = json.loads(json.dumps(row))
    bad["training"]["train_file_sha256"] = "4" * 64
    assert any("train_file_sha256" in e for e in v07.validate_run_row(
        bad, arm="tab-nopos", seed=0, tasks=tasks, file_meta=seed_obj["files"],
    ))
    bad = json.loads(json.dumps(row))
    bad["eval_files"][0]["sha256"] = "5" * 64
    assert any("eval_files" in e for e in v07.validate_run_row(
        bad, arm="tab-nopos", seed=0, tasks=tasks, file_meta=seed_obj["files"],
    ))


def test_tabular_training_sidecar_is_required_to_match_postfreeze_digests(tmp_path):
    data_dir, seed_obj = _tiny_generated_data(tmp_path)
    eval_records = [
        {
            "path": str(data_dir / f"eval-{i}.jsonl"),
            "sha256": seed_obj["files"][f"eval-{i}.jsonl"]["sha256"],
            "n": 2,
        }
        for i in range(5)
    ]
    meta = {
        "arm": "tab-nopos",
        "arch": "nopos",
        "train_file": "train-tab.jsonl",
        "train_file_sha256": seed_obj["files"]["train-tab.jsonl"]["sha256"],
        "seeds_sha256": "3" * 64,
        "eval_files": eval_records,
        "runs": [{"seed": 0}],
    }
    assert v07.validate_tabular_training_metadata(
        meta, arm="tab-nopos", file_meta=seed_obj["files"], seeds_sha256="3" * 64,
    ) == []
    bad = json.loads(json.dumps(meta))
    bad["train_file_sha256"] = "4" * 64
    assert any("train_file_sha256" in e for e in v07.validate_tabular_training_metadata(
        bad, arm="tab-nopos", file_meta=seed_obj["files"], seeds_sha256="3" * 64,
    ))
    bad = json.loads(json.dumps(meta))
    bad["eval_files"][4]["n"] = 999
    assert any("eval_files" in e for e in v07.validate_tabular_training_metadata(
        bad, arm="tab-nopos", file_meta=seed_obj["files"], seeds_sha256="3" * 64,
    ))


def test_analyze_small_synthetic_smoke_fixture(tmp_path):
    data_dir, seed_obj = _tiny_generated_data(
        tmp_path, eval_n=30, train_tab_n=100, train_text_n=30,
    )
    files = v07.load_data_files(data_dir, seed_obj)
    all_tasks = [t for i in range(5) for t in files[f"eval-{i}.jsonl"]]
    rows = [{"seed": seed, "pred": [[] for _ in all_tasks]} for seed in range(3)]
    report = v07.analyze(files, files["train-tab.jsonl"], {"tab-nopos": rows}, resamples=20)
    assert report["schema"] == v07.REPORT_SCHEMA
    assert report["benchmark_version"] == "0.7"
    assert report["binding_floor"] in v07.FLOOR_NAMES
    assert set(report["floors"]) == set(v07.FLOOR_NAMES)
    assert "tab-nopos" in report["contrasts"]
    assert report["contrasts"]["tab-nopos"]["resamples"] == 20
