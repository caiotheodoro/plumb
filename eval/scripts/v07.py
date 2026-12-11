#!/usr/bin/env python3
"""PLUMB-V07-CONFIRM preparation and post-freeze harness CLI.

Prefreeze this program is deliberately useless for measurement: it can print a
draft payload and validate inputs, but freeze/data/report all fail closed while
owner decisions, a pushed annotated freeze tag, authenticated generated files,
or registered rows are absent.  It never trains and never calls a model.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "forge" / "src"))

from plumb_eval import v07  # noqa: E402


def _json_text(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def _write_or_check(text: str, out: Path, check: bool) -> int:
    if check:
        if not out.exists() or out.read_text() != text:
            print(f"STALE: {out} differs or is absent", file=sys.stderr)
            return 1
        print(f"OK: {out} matches")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}")
    return 0


def _refuse(msg: str) -> int:
    print("REFUSED: " + msg, file=sys.stderr)
    return 2


def _load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        raise ValueError(f"cannot read JSON {path}: {exc}") from exc


def _verify_pushed_annotated_tag(tag: str) -> str:
    """Return the tag target commit, or raise unless origin shows that tag."""
    try:
        kind = subprocess.check_output(["git", "cat-file", "-t", tag], text=True, stderr=subprocess.DEVNULL).strip()
        commit = subprocess.check_output(["git", "rev-list", "-n", "1", tag], text=True).strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot resolve local annotated tag {tag!r}") from exc
    if kind != "tag":
        raise ValueError(f"{tag!r} is not an annotated tag object")
    try:
        remote = subprocess.check_output(
            ["git", "ls-remote", "--tags", "origin", tag], text=True, stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot verify pushed tag {tag!r} on origin") from exc
    peeled = None
    lightweight = None
    for line in remote.splitlines():
        sha, ref = line.split("\t", 1)
        if ref == f"refs/tags/{tag}":
            lightweight = sha
        if ref == f"refs/tags/{tag}^{{}}":
            peeled = sha
    if peeled != commit or lightweight is None:
        raise ValueError(f"origin does not show annotated tag {tag!r} peeling to {commit}")
    try:
        subprocess.check_output(
            ["git", "cat-file", "-e", f"{commit}:artifacts/v07/freeze.json"],
            text=True, stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"tag target {commit} does not contain artifacts/v07/freeze.json") from exc
    return commit


def cmd_draft(o) -> int:
    text = _json_text(v07.draft_freeze_payload())
    if o.out:
        return _write_or_check(text, Path(o.out), o.check)
    print(text, end="")
    return 0


def cmd_freeze(o) -> int:
    if not o.payload:
        return _refuse(
            "no payload supplied; use `v07.py draft` for the draft surface, then have the owner fill "
            "resource_caps.instance_hours_cap and supply real pilot readings"
        )
    try:
        proposed = _load_json(Path(o.payload))
        payload = v07.complete_freeze_payload(proposed, ROOT)
    except Exception as exc:
        return _refuse(f"cannot prepare freeze payload: {exc}")

    pilot_path = Path(o.pilot)
    if not pilot_path.exists():
        return _refuse(f"pilot artifact {pilot_path} is absent; P0 has not run on authorized AWS train-split data")
    try:
        pilot = _load_json(pilot_path)
        pilot_errors = v07.validate_pilot_artifact(pilot)
    except Exception as exc:
        return _refuse(f"cannot read pilot artifact: {exc}")
    if pilot_errors:
        return _refuse("invalid pilot artifact: " + "; ".join(pilot_errors))
    power = payload.get("power_assumptions", {}).get("pilot_readings", {})
    if power.get("sha256") != v07.sha256_file(pilot_path):
        return _refuse("payload power_assumptions.pilot_readings.sha256 does not match the pilot artifact")
    for key in ("parse_rate", "across_seed_sd_verdict_accuracy", "tasks_per_second"):
        if power.get(key) != pilot.get(key):
            return _refuse(f"payload pilot reading {key} does not match the pilot artifact")

    errors = v07.validate_freeze_payload(payload)
    if errors:
        return _refuse("invalid freeze payload: " + "; ".join(errors))
    return _write_or_check(_json_text(payload), Path(o.out), o.check)


def cmd_seeds(o) -> int:
    try:
        commit = _verify_pushed_annotated_tag(o.tag)
        got = v07.seeds(o.tag)
        if got["commit"] != commit:
            raise ValueError("tag target changed while deriving seeds")
    except Exception as exc:
        return _refuse(str(exc))
    return _write_or_check(_json_text(got), Path(o.out), o.check) if o.out else print(_json_text(got), end="") or 0


def _load_freeze_and_seeds(freeze_path: Path, seeds_path: Path):
    if not freeze_path.exists():
        raise ValueError(f"freeze artifact {freeze_path} is absent")
    if not seeds_path.exists():
        raise ValueError(f"seeds artifact {seeds_path} is absent")
    freeze = _load_json(freeze_path)
    seed_obj = _load_json(seeds_path)
    errors = v07.validate_freeze_payload(freeze) + v07.validate_seeds_payload(seed_obj)
    if errors:
        raise ValueError("; ".join(errors))
    return freeze, seed_obj


def cmd_data(o) -> int:
    freeze_path = Path(o.freeze)
    seeds_path = Path(o.seeds)
    try:
        freeze, seed_obj = _load_freeze_and_seeds(freeze_path, seeds_path)
    except Exception as exc:
        return _refuse(str(exc))
    if not o.ornith_file:
        return _refuse("the pinned Ornith source file is required; no network fetch or imputation is performed")
    ornith_path = Path(o.ornith_file)
    if not ornith_path.exists():
        return _refuse(f"Ornith source file {ornith_path} is absent")
    want = freeze.get("ornith_source", {}).get("sha256")
    got = v07.sha256_file(ornith_path)
    if got != want:
        return _refuse(f"Ornith source sha256 {got} differs from freeze pin {want}")
    try:
        specs = v07.load_tasks_jsonl(ornith_path)
        updated, _ = v07.generate_data(seed_obj, Path(o.data_dir), specs)
        counts = v07.write_text_arm_datasets(Path(o.data_dir))
        updated["text_arm_source_task_counts"] = counts
    except Exception as exc:
        return _refuse(f"data generation/authentication failed before any measurement: {exc}")
    seeds_path.write_text(_json_text(updated))
    print(f"wrote authenticated v0.7 data under {o.data_dir}; updated digests in {seeds_path}")
    return 0


def _load_report_inputs(o):
    freeze, seed_obj = _load_freeze_and_seeds(Path(o.freeze), Path(o.seeds))
    if not seed_obj.get("contamination", {}).get("clean"):
        raise ValueError("seeds artifact does not record a clean contamination gate")
    files = v07.load_data_files(Path(o.data_dir), seed_obj)
    all_tasks = [t for i in range(5) for t in files[f"eval-{i}.jsonl"]]
    decisions_path = ROOT / "docs" / "DECISIONS.md"
    decisions_text = decisions_path.read_text() if decisions_path.exists() else ""
    rows, row_meta = v07.load_registered_rows(
        Path(o.rows_root), freeze, all_tasks, decisions_text=decisions_text, return_meta=True
    )
    manifest_errors = v07.verify_manifest(Path(o.manifest), Path(o.rows_root))
    if manifest_errors:
        raise ValueError("; ".join(manifest_errors))
    return freeze, seed_obj, files, rows, row_meta


def cmd_floors(o) -> int:
    try:
        freeze, seed_obj, files, _rows, _row_meta = _load_report_inputs(o)
        preds = v07.floor_predictors(files["train-tab.jsonl"])
        tasks = [t for i in range(5) for t in files[f"eval-{i}.jsonl"]]
        from plumb_forge.score import score_predictions, summarize
        out = {}
        for name in v07.FLOOR_NAMES:
            rows = [score_predictions(t.expected, preds[name](t)) for t in tasks]
            out[name] = v07._round_metrics(summarize(rows))
        binding = max(v07.FLOOR_NAMES, key=lambda k: (out[k]["verdict_accuracy"], out[k]["severity_weighted_recall"]))
        text = _json_text({"binding_floor": binding, "floors": out, "freeze_sha256": v07.sha256_file(o.freeze)})
    except Exception as exc:
        return _refuse(str(exc))
    if o.out:
        return _write_or_check(text, Path(o.out), o.check)
    print(text, end="")
    return 0


def cmd_report(o) -> int:
    try:
        freeze, seed_obj, files, rows, row_meta = _load_report_inputs(o)
        report = v07.analyze(files, files["train-tab.jsonl"], rows, incomplete_arms=row_meta["incomplete_arms"])
        report["logged_missing_runs"] = row_meta["logged_missing"]
        errors = v07.validate_report(report, freeze)
        if errors:
            raise ValueError("internal report validation failed: " + "; ".join(errors))
        report["input_digests"] = {
            "freeze_sha256": v07.sha256_file(o.freeze),
            "seeds_sha256": v07.sha256_file(o.seeds),
            "manifest_sha256": v07.sha256_file(o.manifest),
        }
        text = _json_text(report)
    except Exception as exc:
        return _refuse(str(exc))
    return _write_or_check(text, Path(o.out), o.check)


def cmd_manifest(o) -> int:
    rows_root = Path(o.rows_root)
    if not rows_root.exists():
        return _refuse(f"rows root {rows_root} is absent")
    obj = v07.build_manifest(rows_root)
    if not obj["files"]:
        return _refuse("no registered row or raw-archive files exist; refusing an empty manifest")
    return _write_or_check(_json_text(obj), Path(o.out), o.check)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    draft = sub.add_parser("draft", help="print the owner-fillable prefreeze payload draft")
    draft.add_argument("--out")
    draft.add_argument("--check", action="store_true")
    draft.set_defaults(fn=cmd_draft)

    freeze = sub.add_parser("freeze", help="validate/write a real freeze payload after pilot and owner inputs")
    freeze.add_argument("--payload", help="JSON payload proposed by the owner/protocol author")
    freeze.add_argument("--pilot", default=str(ROOT / "artifacts" / "v07" / "pilot.json"))
    freeze.add_argument("--out", default=str(ROOT / "artifacts" / "v07" / "freeze.json"))
    freeze.add_argument("--check", action="store_true")
    freeze.set_defaults(fn=cmd_freeze)

    sd = sub.add_parser("seeds", help="derive seeds only from a pushed annotated freeze tag")
    sd.add_argument("--tag", default="v07-freeze")
    sd.add_argument("--out")
    sd.add_argument("--check", action="store_true")
    sd.set_defaults(fn=cmd_seeds)

    data = sub.add_parser("data", help="generate authenticated post-freeze data")
    data.add_argument("--freeze", default=str(ROOT / "artifacts" / "v07" / "freeze.json"))
    data.add_argument("--seeds", default=str(ROOT / "artifacts" / "v07" / "seeds.json"))
    data.add_argument("--ornith-file")
    data.add_argument("--data-dir", default=str(ROOT / "forge" / "data" / "v07"))
    data.set_defaults(fn=cmd_data)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--freeze", default=str(ROOT / "artifacts" / "v07" / "freeze.json"))
    shared.add_argument("--seeds", default=str(ROOT / "artifacts" / "v07" / "seeds.json"))
    shared.add_argument("--data-dir", default=str(ROOT / "forge" / "data" / "v07"))
    shared.add_argument("--rows-root", default=str(ROOT / "docs" / "artifacts" / "v07" / "rows"))
    shared.add_argument("--manifest", default=str(ROOT / "docs" / "artifacts" / "v07" / "MANIFEST.json"))

    fl = sub.add_parser("floors", parents=[shared], help="compute registered floors only after authenticated inputs exist")
    fl.add_argument("--out")
    fl.add_argument("--check", action="store_true")
    fl.set_defaults(fn=cmd_floors)

    rep = sub.add_parser("report", parents=[shared], help="compute/check the paired report only after registered rows exist")
    rep.add_argument("--out", default=str(ROOT / "docs" / "V07_PAIRED.json"))
    rep.add_argument("--check", action="store_true")
    rep.set_defaults(fn=cmd_report)

    man = sub.add_parser("manifest", help="write/check the row and raw-archive manifest after AWS outputs are copied back")
    man.add_argument("--rows-root", default=str(ROOT / "docs" / "artifacts" / "v07" / "rows"))
    man.add_argument("--out", default=str(ROOT / "docs" / "artifacts" / "v07" / "MANIFEST.json"))
    man.add_argument("--check", action="store_true")
    man.set_defaults(fn=cmd_manifest)

    o = ap.parse_args()
    return o.fn(o)


if __name__ == "__main__":
    raise SystemExit(main())
