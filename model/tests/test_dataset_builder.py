"""Dataset builder: re-render + sha256 self-check + record shape."""

import base64
import hashlib
import json
import random
from pathlib import Path

from plumb_forge.generate import _raw_pixels, render_app, task

from plumb_model.dataset_builder import (
    DEFAULT_TASKS_FILE,
    USER_PROMPT,
    build,
    build_record,
    convert_verdict,
    smoke,
)
from plumb_model.extract import EXTRACT_PROMPT, parse_extraction
from plumb_model.schema import SYSTEM_PROMPT, parse


def _write_tasks(path: Path, *tasks) -> None:
    path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))


def test_convert_verdict_is_camelcase_contract():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    converted = convert_verdict(t.expected)
    assert converted["verdict"] in ("PASS", "FLAG")
    assert isinstance(converted["exceptions"], list)
    if converted["exceptions"]:
        e = converted["exceptions"][0]
        assert set(e) == {"type", "severity", "line", "observed", "corrected",
                          "citation", "correction"}
        assert e["type"] in {
            "MATH_ERROR", "OVERPAYMENT", "CO_EXCEEDED", "TOTAL_MISMATCH",
            "RETAINAGE_ERROR", "PRIOR_PAYMENT_ERROR", "WAIVER_MISSING",
            "DOUBLE_COUNT", "PERCENT_OVERSTATED"}
    assert parse(json.dumps(converted)) is not None


def test_build_record_extract_target_is_printed_payapp():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    rec = build_record(t, target="extract")
    assert rec is not None
    assert rec["user_text"] == EXTRACT_PROMPT
    assert "verdict" not in rec["assistant_json"]
    ext = parse_extraction(rec["assistant_json"])
    assert ext is not None
    assert ext.completed_stored == t.payapp.completed_stored
    assert len(ext.lines) == len(t.payapp.lines)


def test_build_record_extract_uses_view_after_official_hash():
    """sha256 still gates on render_app; the stored PNG is the extract view."""
    t = task(random.Random(7), seed=7, n_exceptions=1)
    rec = build_record(t, target="extract")
    assert rec is not None
    view = base64.b64decode(rec["image_b64"])
    assert view.startswith(b"\x89PNG")
    assert hashlib.sha256(_raw_pixels(view)).hexdigest() != t.image_payapp_sha256
    official = render_app(t.payapp, t.context)
    assert hashlib.sha256(_raw_pixels(official)).hexdigest() == t.image_payapp_sha256


def test_build_record_renders_png_and_matches_sha256():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    rec = build_record(t, target="verdict")
    assert rec is not None
    img = base64.b64decode(rec["image_b64"])
    assert img.startswith(b"\x89PNG")
    from plumb_forge.generate import _raw_pixels
    assert hashlib.sha256(_raw_pixels(img)).hexdigest() == t.image_payapp_sha256
    assert rec["task_id"] == t.task_id
    assert rec["user_text"] == USER_PROMPT
    assert rec["system"] == SYSTEM_PROMPT
    parsed = parse(rec["assistant_json"])
    assert parsed is not None
    assert parsed.verdict == t.expected.verdict


def test_build_record_deterministic():
    t = task(random.Random(7), seed=7, n_exceptions=1)
    assert build_record(t) == build_record(t)


def test_build_writes_shards_and_skips_mismatch(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out_dir = tmp_path / "out"

    stats = build(tasks_file, out_dir, split="all")

    assert stats["sha_checked"] == 1
    assert stats["sha_mismatch"] == 0
    shard = out_dir / "all-shard-0000.jsonl"
    assert shard.exists()
    rec = json.loads(shard.read_text().splitlines()[0])
    assert rec["image_b64"].startswith("iVBOR")
    assert rec["assistant_json"]


def test_build_train_val_split(tmp_path: Path):
    tasks = [task(random.Random(7), seed=7, n_exceptions=1)
             for _ in range(20)]
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, *tasks)
    out_dir = tmp_path / "out"

    build(tasks_file, out_dir, split="train", seed=7)
    build(tasks_file, out_dir, split="val", seed=7)

    train_n = sum(1 for _ in (out_dir / "train-shard-0000.jsonl").read_text().splitlines())
    val_n = sum(1 for _ in (out_dir / "val-shard-0000.jsonl").read_text().splitlines())
    assert train_n + val_n == 20
    assert train_n > 0 and val_n > 0


def test_build_max_tasks_caps(tmp_path: Path):
    tasks = [task(random.Random(7), seed=7, n_exceptions=1)
             for _ in range(10)]
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, *tasks)
    out_dir = tmp_path / "out"

    stats = build(tasks_file, out_dir, split="all", max_tasks=4)

    assert stats["wrote"] == 4


def test_smoke_builds_tiny_dataset(tmp_path: Path):
    tasks = [task(random.Random(7), seed=7, n_exceptions=1)
             for _ in range(20)]
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, *tasks)

    stats = smoke(tasks_file, tmp_path / "smoke", n=8)

    assert stats["wrote"] == 8
    assert stats["sha_mismatch"] == 0


def test_build_benchmark_split_uses_partition(tmp_path: Path):
    tasks = [task(random.Random(7), seed=7, n_exceptions=1)
             for _ in range(10)]
    for t in tasks:
        t.partition = "benchmark"
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, *tasks)

    stats = build(tasks_file, tmp_path / "bench", split="benchmark")
    assert stats["wrote"] == 10
    assert stats["sha_mismatch"] == 0


def test_build_benchmark_split_falls_back_without_partition(tmp_path: Path):
    tasks = [task(random.Random(7), seed=7, n_exceptions=1)
             for _ in range(5)]
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, *tasks)

    stats = build(tasks_file, tmp_path / "bench", split="benchmark")
    assert stats["wrote"] == 5


def test_default_tasks_file_points_at_forge_train():
    assert DEFAULT_TASKS_FILE.name == "train.jsonl"
    assert "forge" in str(DEFAULT_TASKS_FILE)


def test_rendered_bytes_sha_matches_loaded_task(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_exceptions=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    from plumb_forge.schema import Task

    loaded = Task.model_validate_json(tasks_file.read_text().splitlines()[0])
    img = render_app(loaded.payapp, loaded.context)
    assert hashlib.sha256(_raw_pixels(img)).hexdigest() == loaded.image_payapp_sha256


def test_build_record_render_official_trains_on_the_locked_scan():
    """Default trains on the large-type view; --render official trains on the
    scan deployment actually sees. The view-trained adapter reads the scan at
    0.852 field accuracy (Round 3), so the two are not interchangeable."""
    import base64
    import hashlib

    from plumb_forge.generate import _raw_pixels

    from plumb_model.dataset_builder import build_record

    t = task(random.Random(23), seed=23, n_exceptions=1)
    view = build_record(t, target="extract")
    official = build_record(t, target="extract", render="official")
    assert view is not None and official is not None
    assert view["image_b64"] != official["image_b64"]
    got = hashlib.sha256(
        _raw_pixels(base64.b64decode(official["image_b64"]))).hexdigest()
    assert got == t.image_payapp_sha256
    # the target JSON is identical either way -- only the image changes
    assert view["assistant_json"] == official["assistant_json"]
