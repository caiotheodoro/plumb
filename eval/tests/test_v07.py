from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from plumb_forge.generate import benchmark_tasks

from plumb_eval import v07

ROOT = Path(__file__).resolve().parents[2]


def pilot_fixture(**updates):
    pilot = {
        "schema": "plumb.v07_pilot/1",
        "partition": "train",
        "seeds": dict(v07.PILOT_SEEDS),
        "training_seeds_completed": [0, 1, 2],
        "parse_rate": 1.0,
        "across_seed_sd_verdict_accuracy": 0.0,
        "tasks_per_second": 1.0,
        "provenance": {
            "instance_type": "g5.xlarge",
            "training_command": "uv run python scripts/hf_train_text.py --print-config",
            "evaluation_command": "uv run python scripts/hf_eval_text.py --print-config",
            "completed_at_utc": "2026-12-11T00:00:00+00:00",
        },
    }
    pilot.update(updates)
    return pilot


def add_raw_link(row: dict, arm: str, seed: int, tasks, members: dict[str, bytes]) -> dict:
    name = f"{arm}-seed{seed}.raw.jsonl"
    payload = "".join(
        json.dumps({"task_id": t.task_id, "raw_completion": "[]"}, separators=(",", ":")) + "\n"
        for t in tasks
    ).encode()
    members[name] = payload
    row["raw_completions_file"] = name
    row["raw_completions_sha256"] = hashlib.sha256(payload).hexdigest()
    return row


def write_raw_archive(rows_root: Path, members: dict[str, bytes]) -> None:
    raw_dir = rows_root.parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(raw_dir / "evidence.tar.xz", "w:xz") as tf:
        for name, payload in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))


def test_seed_rule_is_deterministic_and_avoids_reserved():
    commit = "0123456789abcdef0123456789abcdef01234567"
    one = v07.seeds_for_commit(commit)
    two = v07.seeds_for_commit(commit)
    assert one == two
    assert len(one["eval"]) == 5
    for triple in one["eval"]:
        assert set(triple) == {"main", "position", "cue"}
        assert not (set(triple.values()) & v07.RESERVED)
    assert set(one["train"]) == {"tab", "text", "ornith-spec"}
    for triple in one["train"].values():
        assert set(triple) == {"main", "position", "cue"}


def test_seed_rule_skips_reserved_collision():
    commit = "0123456789abcdef0123456789abcdef01234567"
    first = v07.seeds_for_commit(commit)["eval"][0]
    reserved = set(v07.RESERVED) | set(first.values())
    moved = v07.seeds_for_commit(commit, reserved)["eval"][0]
    assert moved != first
    assert not (set(moved.values()) & reserved)


def test_power_arithmetic_matches_protocol_values():
    got = v07.power_summary()
    assert got["se0"] == pytest.approx(0.015051, abs=1e-6)
    assert got["sigma_d2"] == pytest.approx(0.2206, abs=1e-4)
    assert got["sigma_d"] == pytest.approx(0.4697, abs=1e-4)
    assert got["power_text_k5"] == pytest.approx(0.947, abs=0.001)
    assert got["power_tabular_k10"] == pytest.approx(0.968, abs=0.001)
    assert got["mde_n5000_k5"] == pytest.approx(0.0275, abs=1e-4)


def test_ornith_spec_preserves_mix_and_extra_draws():
    specs = benchmark_tasks(4246, 8, 307, cue_seed=408, cue_version="0.5")
    seeds = {"main": 123456, "position": 234567, "cue": 345678}
    out = v07.ornith_spec_tasks(specs, seeds, extra=5, cue_version="0.5")
    again = v07.ornith_spec_tasks(specs, seeds, extra=5, cue_version="0.5")
    assert len(out) == len(specs) + 5
    assert [t.model_dump(mode="json") for t in out] == [t.model_dump(mode="json") for t in again]
    # The five extras reproducibly duplicate positions in the source list.
    pick_positions = [7, 7, 3, 0, 3]
    for redrawn, source_i in zip(out[len(specs):], pick_positions, strict=True):
        src = specs[source_i]
        assert sorted(
            {e.type for e in redrawn.expected.exceptions}, key=lambda x: x.value
        ) == sorted({e.type for e in src.expected.exceptions}, key=lambda x: x.value)
        assert redrawn.difficulty == src.difficulty
        assert redrawn.context.state == src.context.state


def test_ornith_spec_uses_the_v07_generator_spec_by_default():
    specs = benchmark_tasks(4246, 1, 307, cue_seed=408, cue_version="0.5")
    out = v07.ornith_spec_tasks(specs, {"main": 1, "position": 2, "cue": 3})
    assert len(out) == 1
    assert out[0].benchmark_version == "0.7"
    assert sorted({e.type for e in out[0].expected.exceptions}, key=lambda x: x.value) == \
        sorted({e.type for e in specs[0].expected.exceptions}, key=lambda x: x.value)
    assert out[0].difficulty == specs[0].difficulty
    assert out[0].context.state == specs[0].context.state


def test_freeze_payload_validation_fails_closed_without_owner_inputs():
    payload = {"schema": "plumb.v07_freeze/1", "protocol_version": "PLUMB-V07-CONFIRM"}
    errors = v07.validate_freeze_payload(payload)
    assert "resource_caps.instance_hours_cap is an owner decision and is absent" in errors
    assert "ornith_source revision/sha256 are unavailable" in errors
    assert "missing arms" in errors


def test_cli_refuses_real_measurement_modes():
    script = ROOT / "eval" / "scripts" / "v07.py"
    for args in (["data"], ["report"], ["report", "--check"]):
        proc = subprocess.run(
            [sys.executable, str(script), *args], text=True, capture_output=True, check=False
        )
        assert proc.returncode == 2
        assert "REFUSED" in proc.stderr


def test_draft_payload_is_complete_but_invalid_until_owner_and_pilot_inputs():
    draft = v07.draft_freeze_payload()
    assert draft["schema"] == "plumb.v07_freeze/1"
    assert draft["resource_caps"]["instance_type"] == "g5.xlarge"
    assert draft["resource_caps"]["instance_hours_cap"] is None
    assert draft["power_assumptions"]["pilot_readings"]["parse_rate"] is None
    assert draft["power_assumptions"]["power_text_k5"] == pytest.approx(0.947, abs=0.001)
    assert draft["arms"]["primary"] == list(v07.PRIMARY_ARMS)
    assert draft["floors"] == list(v07.FLOOR_NAMES)
    assert draft["deviations"] == []
    errors = v07.validate_freeze_payload(draft)
    assert "resource_caps.instance_hours_cap is an owner decision and is absent" in errors
    assert any(e.startswith("pilot reading parse_rate") for e in errors)


def test_cli_freeze_accepts_only_owner_completed_payload_with_matching_pilot(tmp_path):
    pilot = pilot_fixture(
        parse_rate=0.99, across_seed_sd_verdict_accuracy=0.001, tasks_per_second=2.0,
    )
    pilot_path = tmp_path / "pilot.json"
    pilot_path.write_text(json.dumps(pilot))
    payload = v07.draft_freeze_payload()
    payload["resource_caps"]["instance_hours_cap"] = 1
    sha = __import__("hashlib").sha256(pilot_path.read_bytes()).hexdigest()
    payload["power_assumptions"]["pilot_readings"].update({
        "sha256": sha,
        "parse_rate": pilot["parse_rate"],
        "across_seed_sd_verdict_accuracy": pilot["across_seed_sd_verdict_accuracy"],
        "tasks_per_second": pilot["tasks_per_second"],
    })
    src = tmp_path / "payload.json"
    out = tmp_path / "freeze.json"
    src.write_text(json.dumps(payload))
    proc = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "scripts" / "v07.py"), "freeze",
         "--payload", str(src), "--pilot", str(pilot_path), "--out", str(out)],
        text=True, capture_output=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(out.read_text())
    assert got["resource_caps"]["instance_hours_cap"] == 1
    assert got["created_at_utc"] and got["code_commit"] and got["code_tree_sha256"]
    assert "payload_status" not in got


def test_text_seed_count_pilot_override_is_fail_closed():
    assert v07.planned_text_seed_count(0.0077) == 5
    assert v07.planned_text_seed_count(0.0154) == 10
    assert v07.planned_text_seed_count(0.01) == 9
    payload = v07.draft_freeze_payload()
    # Simulate an owner-filled object whose pilot requires more than the draft
    # five text seeds.  The freeze validator must reject the unadjusted plan.
    payload["resource_caps"]["instance_hours_cap"] = 1
    payload["power_assumptions"]["pilot_readings"].update({
        "sha256": "0" * 64, "parse_rate": 1.0,
        "across_seed_sd_verdict_accuracy": 0.01, "tasks_per_second": 1.0,
    })
    errors = v07.validate_freeze_payload(payload)
    assert any("arms.seed_counts.text-hs-223 must be 9" in e for e in errors)


def test_cli_freeze_refuses_blank_owner_cap_even_with_pilot(tmp_path):
    pilot = pilot_fixture()
    pilot_path = tmp_path / "pilot.json"
    pilot_path.write_text(json.dumps(pilot))
    payload = v07.draft_freeze_payload()
    sha = __import__("hashlib").sha256(pilot_path.read_bytes()).hexdigest()
    payload["power_assumptions"]["pilot_readings"].update({
        "sha256": sha, "parse_rate": 1.0, "across_seed_sd_verdict_accuracy": 0.0,
        "tasks_per_second": 1.0,
    })
    src = tmp_path / "payload.json"
    src.write_text(json.dumps(payload))
    proc = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "scripts" / "v07.py"), "freeze",
         "--payload", str(src), "--pilot", str(pilot_path), "--out", str(tmp_path / "freeze.json")],
        text=True, capture_output=True, check=False,
    )
    assert proc.returncode == 2
    assert "instance_hours_cap" in proc.stderr


def test_prefreeze_tree_has_no_v07_evidence_or_fabricated_outputs():
    """While the pushed freeze tag is absent, no v0.7 evidentiary object may exist."""
    tag = subprocess.run(["git", "cat-file", "-t", "v07-freeze"], cwd=ROOT,
                         text=True, capture_output=True, check=False)
    if tag.returncode != 0:
        forbidden = [
            ROOT / "artifacts" / "v07",
            ROOT / "docs" / "artifacts" / "v07",
            ROOT / "docs" / "V07_PAIRED.json",
            ROOT / "forge" / "data" / "v07",
            ROOT / "curriculum" / "adapters",
        ]
        for path in forbidden:
            assert not path.exists(), f"prefreeze fabrication or measurement output exists: {path}"


def test_seed_and_data_commands_fail_closed_without_freeze_provenance(tmp_path):
    script = ROOT / "eval" / "scripts" / "v07.py"
    for args in (
        ["seeds", "--out", str(tmp_path / "seeds.json")],
        ["data", "--seeds", str(tmp_path / "seeds.json"), "--data-dir", str(tmp_path / "data")],
        ["floors"],
        ["report", "--check"],
        ["manifest"],
    ):
        proc = subprocess.run([sys.executable, str(script), *args], text=True,
                              capture_output=True, check=False)
        assert proc.returncode == 2, (args, proc.stdout, proc.stderr)
        assert "REFUSED" in proc.stderr
        assert not (tmp_path / "seeds.json").exists()


def test_run_row_validation_rejects_fabricated_or_misaligned_predictions():
    tasks = benchmark_tasks(991, 2, 992, cue_seed=993, cue_version="0.7", render_image=False)
    good = {
        "schema": v07.ROWS_SCHEMA,
        "arm": "text-hs-223",
        "seed": 0,
        "benchmark_version": "0.7",
        "task_ids_sha256": v07.task_ids_sha256(tasks),
        "pred": [[], None],
        "raw_completions_file": "text-hs-223-seed0.raw.jsonl",
        "raw_completions_sha256": "0" * 64,
    }
    assert v07.validate_run_row(good, arm="text-hs-223", seed=0, tasks=tasks) == []
    bad = dict(good, pred=[[]])
    assert any("one entry per evaluation task" in e for e in
               v07.validate_run_row(bad, arm="text-hs-223", seed=0, tasks=tasks))
    bad = dict(good, task_ids_sha256="0" * 64)
    assert any("task_ids_sha256" in e for e in
               v07.validate_run_row(bad, arm="text-hs-223", seed=0, tasks=tasks))
    bad = dict(good, pred=[[["MATH_ERROR", "HIGH", ""]], None])
    # Wrong length entries are rejected; a correct entry has exactly type/severity/line.
    bad["pred"][0][0].append("extra")
    assert any("exactly" in e or "[type, severity, line]" in e for e in
               v07.validate_run_row(bad, arm="text-hs-223", seed=0, tasks=tasks))


def test_tiny_data_generation_is_deterministic_authenticated_and_gated(tmp_path):
    commit = "0123456789abcdef0123456789abcdef01234567"
    seed_obj = v07.seeds_for_commit(commit)
    seed_obj.update({"schema": v07.SEEDS_SCHEMA, "benchmark_version": "0.7",
                     "tag": "test-fixture", "seed_rule_sha256": v07.sha256_text(v07.SEED_RULE_TEXT), "files": {}})
    specs = benchmark_tasks(30000, 58, 30301, cue_seed=30401, cue_version="0.5", render_image=False)
    data_dir = tmp_path / "data"
    updated, meta = v07.generate_data(
        seed_obj, data_dir, specs, eval_n=2, train_tab_n=4, train_text_n=4,
        render_image=False,
    )
    assert len(meta) == 8
    assert updated["contamination"]["clean"] is True
    assert len(v07.load_tasks_jsonl(data_dir / "train-tab.jsonl")) == 4
    assert len(v07.load_tasks_jsonl(data_dir / "ornith-spec.jsonl")) == 96
    loaded = v07.load_data_files(data_dir, updated)
    assert len(loaded["eval-0.jsonl"]) == 2
    # Tampering with a generated file is an authentication failure, never a row.
    path = data_dir / "eval-0.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="differs from seeds artifact"):
        v07.load_data_files(data_dir, updated)


def test_manifest_detects_missing_and_stale_row_digests(tmp_path):
    rows = tmp_path / "rows" / "text-hs-223"
    rows.mkdir(parents=True)
    row_file = rows / "seed0.json"
    row_file.write_text(json.dumps({"fixture": True}))
    write_raw_archive(tmp_path / "rows", {})
    manifest = v07.build_manifest(tmp_path / "rows")
    assert manifest["files"]["rows/text-hs-223/seed0.json"]["sha256"] == v07.sha256_file(row_file)
    mpath = tmp_path / "MANIFEST.json"
    mpath.write_text(json.dumps(manifest))
    assert v07.verify_manifest(mpath, tmp_path / "rows") == []
    row_file.write_text(json.dumps({"fixture": "tampered"}))
    assert v07.verify_manifest(mpath, tmp_path / "rows")


def test_manifest_rejects_dynamic_one_way_key_set_bypasses(tmp_path):
    rows = tmp_path / "rows" / "text-hs-223"
    rows.mkdir(parents=True)
    row_file = rows / "seed0.json"
    row_file.write_text(json.dumps({"fixture": True}))
    write_raw_archive(tmp_path / "rows", {})
    manifest = v07.build_manifest(tmp_path / "rows")
    mpath = tmp_path / "MANIFEST.json"
    mpath.write_text(json.dumps(manifest))
    assert v07.verify_manifest(mpath, tmp_path / "rows") == []

    row_file.unlink()
    errors = v07.verify_manifest(mpath, tmp_path / "rows")
    assert any("keys absent on disk" in e for e in errors)

    row_file.write_text(json.dumps({"fixture": True}))
    dropped = json.loads(json.dumps(manifest))
    dropped["files"].pop("rows/text-hs-223/seed0.json")
    mpath.write_text(json.dumps(dropped))
    errors = v07.verify_manifest(mpath, tmp_path / "rows")
    assert any("missing present evidence keys" in e for e in errors)

    forged = json.loads(json.dumps(manifest))
    forged["files"]["raw/nonexistent.tar.xz"] = {"sha256": "0" * 64, "bytes": 1}
    mpath.write_text(json.dumps(forged))
    errors = v07.verify_manifest(mpath, tmp_path / "rows")
    assert any("keys absent on disk" in e for e in errors)


def test_every_registered_run_present_or_logged(tmp_path):
    tasks = benchmark_tasks(991, 2, 992, cue_seed=993, cue_version="0.7", render_image=False)
    freeze = {"arms": {"seed_counts": dict(v07.ARM_SEED_COUNTS)}, "deviations": []}
    rows_root = tmp_path / "rows"
    pred = [[], None]
    digest = v07.task_ids_sha256(tasks)
    raw_members: dict[str, bytes] = {}
    seeds_sha = "3" * 64
    file_meta = {
        **{f"eval-{i}.jsonl": {"sha256": hashlib.sha256(f"eval{i}".encode()).hexdigest(), "n": 1} for i in range(5)},
        "train-tab.jsonl": {"sha256": "a" * 64, "n": 1},
    }
    eval_records = [
        {"path": f"/fixture/eval-{i}.jsonl", "sha256": file_meta[f"eval-{i}.jsonl"]["sha256"], "n": 1}
        for i in range(5)
    ]
    for arm in tuple(v07.PRIMARY_ARMS) + tuple(v07.SECONDARY_ARMS):
        nseed = int(freeze["arms"]["seed_counts"][arm])
        # In this fixture three text seeds are complete and seeds 3-4 are the
        # registered shortfall; tab-nopos seed 9 is missing.
        text_limit = 3 if arm.startswith("text-") else nseed
        for seed in range(text_limit):
            if arm == "tab-nopos" and seed == 9:
                continue
            d = rows_root / arm
            d.mkdir(parents=True, exist_ok=True)
            row = add_raw_link({
                "schema": v07.ROWS_SCHEMA, "arm": arm, "seed": seed,
                "benchmark_version": "0.7", "task_ids_sha256": digest, "pred": pred,
                "eval_files": eval_records,
            }, arm, seed, tasks, raw_members)
            if arm.startswith("tab-"):
                arch = arm.removeprefix("tab-")
                row["training"] = {
                    "arch": arch, "train_file": "train-tab.jsonl",
                    "train_file_sha256": file_meta["train-tab.jsonl"]["sha256"], "seeds_sha256": seeds_sha,
                }
                training_meta = {
                    "arm": arm, "arch": arch, "train_file": "train-tab.jsonl",
                    "train_file_sha256": file_meta["train-tab.jsonl"]["sha256"], "seeds_sha256": seeds_sha,
                    "eval_files": eval_records, "runs": [{"seed": seed}],
                }
                (d / "_training.json").write_text(json.dumps(training_meta))
            else:
                row.update({
                    "base_repo": v07.TEXT_RECIPE["base_model_repo"],
                    "base_revision": v07.TEXT_RECIPE["base_model_revision"],
                    "adapter": f"fixture-adapters/{arm}/seed{seed}",
                    "recipe": {
                        "decoding": "greedy", "max_new_tokens": 300,
                        "system_prompt_sha256": v07.TEXT_RECIPE["system_prompt_sha256"],
                    },
                })
            (d / f"seed{seed}.json").write_text(json.dumps(row))
    write_raw_archive(rows_root, raw_members)
    with pytest.raises(FileNotFoundError, match="no dated deviation names it"):
        v07.load_registered_rows(rows_root, freeze, tasks)
    decisions = (
        "## R99. v0.7 budget deviation\n\n"
        "tab-nopos seed 9 and every text arm seed 3 and seed 4 are missing because the "
        "registered resource cap was reached; the affected seeds are named here.\n"
    )
    # Generic wording does not cover individual missing text seeds. Name them explicitly.
    decisions += "\n".join(
        f"{arm} seed {seed} is missing under the same cap deviation."
        for arm in tuple(v07.PRIMARY_ARMS) + tuple(v07.SECONDARY_ARMS) if arm.startswith("text-")
        for seed in (3, 4)
    )
    rows, meta = v07.load_registered_rows(
        rows_root, freeze, tasks, decisions_text=decisions, return_meta=True,
        file_meta=file_meta, seeds_sha256=seeds_sha,
    )
    assert len(rows["text-hs-223"]) == 3
    extra = rows_root / "tab-nopos" / "seed99.json"
    extra.write_text((rows_root / "tab-nopos" / "seed0.json").read_text())
    with pytest.raises(ValueError, match="unregistered row"):
        v07.load_registered_rows(rows_root, freeze, tasks, decisions_text=decisions)
    extra.unlink()
    assert len(rows["tab-nopos"]) == 9
    assert {"arm": "tab-nopos", "seed": 9} in meta["logged_missing"]
    sidecar = rows_root / "tab-nopos" / "_training.json"
    sidecar_bytes = sidecar.read_bytes()
    sidecar.unlink()
    with pytest.raises(FileNotFoundError, match="training metadata"):
        v07.load_registered_rows(
            rows_root, freeze, tasks, decisions_text=decisions,
            file_meta=file_meta, seeds_sha256=seeds_sha,
        )
    sidecar.write_bytes(sidecar_bytes)
    # If an entire text primary drops below three complete seeds, only an
    # explicit incomplete-arm decision lets the reduced family proceed.
    import shutil
    shutil.rmtree(rows_root / "text-hs-223")
    with pytest.raises(FileNotFoundError, match="no dated deviation names it"):
        v07.load_registered_rows(rows_root, freeze, tasks, decisions_text=decisions)
    rows2, meta2 = v07.load_registered_rows(
        rows_root, freeze, tasks,
        decisions_text=decisions + "\ntext-hs-223 seed 0, seed 1 and seed 2 are absent; text-hs-223 is incomplete; Holm is rerun on remaining primary arms.\n",
        return_meta=True, file_meta=file_meta, seeds_sha256=seeds_sha,
    )
    assert "text-hs-223" not in rows2
    assert meta2["incomplete_arms"] == ["text-hs-223"]
