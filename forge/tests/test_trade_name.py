"""Benchmark v0.7: v0.5's twin streams with one trade name repaired.

These are generator regression tests, not a generated v0.7 benchmark or an
evaluation outcome. The first-row digests pin the historical versions'
serialized bytes so this version gate cannot silently move them.
"""

from __future__ import annotations

import hashlib
import json

from plumb_forge.cli import cli
from plumb_forge.generate import CUE_BANDS, WORK, WORK_V07, benchmark_tasks
from plumb_forge.verify import verify_task
from plumb_forge.version import (
    CUE_VERSIONS,
    KNOWN_VERSIONS,
    ROUNDING,
    TRADE_NAME_FIX_VERSION,
    task_rounding,
    tasks_version,
)

# SHA-256 of the first serialized JSONL row (the model_dump_json line plus
# the newline), generated at seed 777 / position 303 / cue 404 as applicable.
# They are test vectors for byte identity, not measurement results.
FIRST_ROW_JSONL_SHA256 = {
    "0.2": "9f2fbde5b4605eb5a471a6364467d193c36b7bec629f02edfbff1d812d9f6955",
    "0.3": "c30aed79c7f3d82c5c694dcbaee67de262a2beb8e2f7e90a7fb9296efdf00426",
    "0.4": "a99230bbef41def6e608576b8c16afc6a612249c7bcfc2012b44f1b3cff0f319",
    "0.5": "fd0d66510d923448ba3001125ba19f688a1681d2d932975379287a64bd1bd6cc",
}


def _first_row(version: str):
    if version == "0.2":
        return benchmark_tasks(777, 1)[0]
    if version == "0.3":
        return benchmark_tasks(777, 1, 303)[0]
    return benchmark_tasks(777, 1, 303, cue_seed=404, cue_version=version)[0]


def _without_registered_version_and_downstream_hashes(task) -> str:
    d = json.loads(task.model_dump_json())
    d.pop("benchmark_version", None)
    # Signatures and rendered pixels are downstream of the corrected text:
    # they are allowed to differ exactly when that text is emitted, so the
    # twin proof compares every other field here and tests those fields
    # separately below.
    d.pop("signature", None)
    d.pop("image_payapp_sha256", None)
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def test_v07_vocabulary():
    assert "Speculaing" not in WORK_V07
    assert "Specialties" in WORK_V07
    assert len(set(WORK_V07)) == len(WORK_V07) == len(WORK)
    assert all(len(w) <= 21 for w in WORK_V07)
    assert [a for a, b in zip(WORK, WORK_V07, strict=True) if a != b] == ["Speculaing"]


def test_v07_is_registered_as_decimal_cue_version():
    assert TRADE_NAME_FIX_VERSION == "0.7"
    assert "0.7" in KNOWN_VERSIONS and "0.7" in CUE_VERSIONS
    assert ROUNDING["0.7"] == "decimal"
    assert CUE_BANDS["0.7"] == CUE_BANDS["0.5"]
    cmd = cli.commands["benchmark"]
    choice = next(p for p in cmd.params if p.name == "cue_version").type
    assert choice.choices == ("0.4", "0.5", "0.7")


def test_v07_is_v05_with_one_string_swapped():
    # Image rendering is deterministic from content and consumes no generator
    # randomness. Omitting it keeps this proof fast; the rendered first-row
    # regression vectors below cover the rendered serialization path.
    v05 = benchmark_tasks(777, 200, 303, cue_seed=404, cue_version="0.5",
                          render_image=False)
    v07 = benchmark_tasks(777, 200, 303, cue_seed=404, cue_version="0.7",
                          render_image=False)
    assert len(v05) == len(v07) == 200
    assert tasks_version(v05) == "0.5" and tasks_version(v07) == "0.7"
    assert task_rounding(v07[0]) == "decimal"
    n_text = 0
    for a, b in zip(v05, v07, strict=True):
        assert a.task_id == b.task_id
        assert [e.type for e in a.expected.exceptions] == [
            e.type for e in b.expected.exceptions]
        ja = a.payapp.model_dump_json().replace("Speculaing", "Specialties")
        assert ja == b.payapp.model_dump_json()
        ca = a.context.model_dump_json().replace("Speculaing", "Specialties")
        assert ca == b.context.model_dump_json()
        ea = a.expected.model_dump_json().replace("Speculaing", "Specialties")
        assert ea == b.expected.model_dump_json()
        na = _without_registered_version_and_downstream_hashes(a).replace(
            "Speculaing", "Specialties")
        nb = _without_registered_version_and_downstream_hashes(b)
        assert na == nb
        if "Speculaing" in a.payapp.model_dump_json():
            n_text += 1
            assert "Specialties" in b.payapp.model_dump_json()
            assert a.signature != b.signature
        else:
            assert a.signature == b.signature
        assert b.expected == verify_task(b)
    # The fixed seed exercises the replaced vocabulary position many times;
    # a nonzero assertion avoids a vacuous string-swap proof.
    assert n_text > 0


def test_historical_first_row_bytes_are_pinned():
    for version, expected in FIRST_ROW_JSONL_SHA256.items():
        row = _first_row(version).model_dump_json() + "\n"
        assert hashlib.sha256(row.encode()).hexdigest() == expected
        assert "Specialties" not in row


def test_v07_first_row_differs_from_v05_only_in_the_registered_stamp_when_text_is_absent():
    a = _first_row("0.5")
    b = _first_row("0.7")
    assert "Speculaing" not in a.model_dump_json()
    da, db = json.loads(a.model_dump_json()), json.loads(b.model_dump_json())
    assert da.pop("benchmark_version") == "0.5"
    assert db.pop("benchmark_version") == "0.7"
    assert da == db


def test_published_v02_rows_named_in_issue_keep_the_original_text():
    ids = {"pay-777-616665647", "pay-777-930266245",
           "pay-777-240571666", "pay-777-033075591"}
    tasks = [t for t in benchmark_tasks(777, 1000, render_image=False)
             if t.task_id in ids]
    assert len(tasks) == 4
    by_id = {t.task_id: t for t in tasks}
    carrying = {"pay-777-616665647", "pay-777-930266245", "pay-777-033075591"}
    for task_id in carrying:
        t = by_id[task_id]
        assert any(line.description == "Speculaing" for line in t.payapp.lines)
        assert "Speculaing" in t.context.prior_cumulative
        assert "Specialties" not in t.model_dump_json()
    # Reading the regenerated rows first matters: this fourth id named in the
    # issue does not carry the misspelled string in the current v0.2 draw.
    # Pinning its actual content is the regression control; asserting the
    # issue's example literally would fabricate a row property.
    fourth = by_id["pay-777-240571666"]
    assert "Speculaing" not in fourth.model_dump_json()
    assert "Specialties" not in fourth.model_dump_json()
