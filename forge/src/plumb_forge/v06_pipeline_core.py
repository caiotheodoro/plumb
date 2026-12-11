"""PLUMB-V06-SCAN harness.

Stages are explicit so the freeze/comparator/control machinery exists before
any benchmark model inference. All generated raw evidence is local-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from plumb_forge.v06_spec import (
    AUDIT_N_PER_SEED,
    AUDIT_QUADRUPLES,
    CHAR_PITCH,
    DECODING,
    DESIGN_QUADRUPLES,
    DIRECT_EVIDENCE_EXEMPTIONS,
    FONT_BOLD_PATH,
    FONT_PATH,
    FONT_SIZE,
    LEGIBILITY_MIN_CHAR_AGREEMENT,
    LINE_PITCH,
    MAX_ROTATION_DEG,
    MODEL,
    MODEL_N_PER_SEED,
    MODEL_QUADRUPLES,
    NUISANCE_FIELDS,
    NUISANCE_TOLERANCES,
    PAGE_HEIGHT,
    PAGE_WIDTH,
    PAGES_PER_TASK,
    PAPER_TOKEN_BUDGET,
    POWER_ASSUMPTIONS,
    PRE_REGISTERED_READINGS,
    PROMPT,
    PROTOCOL_VERSION,
    RESOURCE_CAPS,
    RUNTIME,
    SHUFFLE_PERMUTATIONS,
    SHUFFLE_SEED,
    STABILITY_REPEAT_N,
    STOP_RULES,
    TRAIN_QUADRUPLE,
)

_SOURCE_ROOT = Path(__file__).resolve().parents[3]
ROOT = _SOURCE_ROOT
if os.environ.get("PLUMB_REPO_ROOT"):
    ROOT = Path(os.environ["PLUMB_REPO_ROOT"]).resolve()
    if not ((ROOT / "Makefile").is_file() and (ROOT / "forge" / "pyproject.toml").is_file()):
        raise RuntimeError(f"PLUMB_REPO_ROOT does not name a plumb checkout: {ROOT}")
elif (_SOURCE_ROOT / "Makefile").is_file() and (_SOURCE_ROOT / "forge" / "pyproject.toml").is_file():
    pass
else:
    _found = None
    for _candidate in (Path.cwd().resolve(), *Path.cwd().resolve().parents):
        _repo = _candidate.parent if _candidate.name == "forge" else _candidate
        if (_repo / "Makefile").is_file() and (_repo / "forge" / "pyproject.toml").is_file():
            _found = _repo
            break
    if _found is None:
        raise RuntimeError(
            "plumb_forge.v06_pipeline_core is installed as a non-editable package and no repository "
            "root was found from the working directory; run from the checkout or set PLUMB_REPO_ROOT"
        )
    ROOT = _found

ART = ROOT / "artifacts" / "v06"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_default(o):
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    if hasattr(o, "value"):
        return o.value
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    raise TypeError(f"not json serializable: {type(o)!r}")


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=json_default) + "\n")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, default=json_default, separators=(",", ":")) + "\n")


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def working_tree_hash() -> str:
    """Hash tracked-file names and working-tree bytes, plus untracked source names.

    This is not a git tree object; it is an exact reproducibility fingerprint
    of the source state used to create the freeze artifact.
    """
    files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    h = hashlib.sha256()
    for name in sorted(files):
        p = ROOT / name
        if not p.is_file() or ".venv" in p.parts:
            continue
        h.update(name.encode() + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def base_artifact(schema: str) -> dict:
    return {
        "schema": schema,
        "protocol_version": PROTOCOL_VERSION,
        "benchmark_version": "0.6",
        "created_at_utc": utcnow(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_tree_sha256": working_tree_hash(),
        "deviations": [],
    }


def freeze(out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"v0.6 freeze is closed; refusing to overwrite {out}")
    obj = base_artifact("plumb.v06_freeze/1")
    obj.update({
        "repo_commit": obj["code_commit"],
        "models": [MODEL],
        "runtime": {**RUNTIME, "binary_sha256": "recorded_after_build", "endpoint": RUNTIME["endpoint"]},
        "decoding": DECODING,
        "seeds": {
            "design": DESIGN_QUADRUPLES,
            "audit": AUDIT_QUADRUPLES,
            "model_eval": MODEL_QUADRUPLES,
            "train": TRAIN_QUADRUPLE,
            "shuffle": SHUFFLE_SEED,
            "bootstrap": 11,
            "seed_derivation": "audit streams SHA256-whitened from PLUMB-V06-SCAN audit i stream j; fixed before registered measurement",
        },
        "sample_plan": {"audit_n_per_seed": AUDIT_N_PER_SEED, "model_seeds": 10,
                        "model_n_per_seed": MODEL_N_PER_SEED,
                        "selection": 'sha256("plumb-v06:"+task_id) ascending within each seed'},
        "prompt_sha256": sha_text(PROMPT),
        "prompt": PROMPT,
        "stop_rules_sha256": sha_text(json.dumps(STOP_RULES, sort_keys=True, separators=(",", ":"))),
        "stop_rules": STOP_RULES,
        "resource_caps": RESOURCE_CAPS,
        "paper_token_budget": PAPER_TOKEN_BUDGET,
        "power_assumptions": POWER_ASSUMPTIONS,
        "pre_registered_readings": PRE_REGISTERED_READINGS,
        "nuisance_fields": NUISANCE_FIELDS,
        "direct_evidence_exemptions": DIRECT_EVIDENCE_EXEMPTIONS,
        "nuisance_tolerances": NUISANCE_TOLERANCES,
        "mutation_ordering": "first five eligible forms in sha256('plumb-v06:'+task_id) order per seed and mutation type",
        "stability_repeat_n": STABILITY_REPEAT_N,
        "shuffle_permutations": SHUFFLE_PERMUTATIONS,
        "balancing_fallback": NUISANCE_TOLERANCES["fallback"],
        "oracle_contract": {
            "percent_tolerance": 0.0005,
            "percent_rounding_semantics": "printed three-decimal percent compared with cent-exact cumulative/contract; boundary equality is not an exception; no retainage rounding involved",
            "money_tolerance": 0.005,
            "retainage_rounding": "Decimal exact product of printed figures, ROUND_HALF_UP to cents",
            "schema_invalid": "non-finite, missing, unit-inconsistent, or negative-where-forbidden numeric fields; signed evidence is allowed for this_period, balance and current_due",
        },
        "rendering": {
            "page_width": PAGE_WIDTH, "page_height": PAGE_HEIGHT,
            "pages_per_task": PAGES_PER_TASK, "font_path": FONT_PATH,
            "font_bold_path": FONT_BOLD_PATH,
            "font_sha256": sha_file(Path(FONT_PATH)) if Path(FONT_PATH).exists() else None,
            "font_bold_sha256": sha_file(Path(FONT_BOLD_PATH)) if Path(FONT_BOLD_PATH).exists() else None,
            "font_size": FONT_SIZE, "char_pitch": CHAR_PITCH, "line_pitch": LINE_PITCH,
            "max_rotation_deg": MAX_ROTATION_DEG, "rotation_resample": "PIL nearest neighbour",
            "noise": "30-100 light-gray single-pixel speckles per page; no blur",
            "legibility_min_char_agreement": LEGIBILITY_MIN_CHAR_AGREEMENT,
            "legibility_decode_mode": "guided_layout_replay_generation_gate; comparator remains image-only/blind",
        },
        "system": {"platform": platform.platform(), "python": sys.version,
                   "cpu": platform.processor(), "machine": platform.machine()},
    })
    build_path = ART / "runtime_build.json"
    if build_path.exists():
        build = json.loads(build_path.read_text())
        obj["runtime"].update({
            "binary_sha256": build["binary_sha256"], "binary_path": build["binary_path"],
            "compiler": build["compiler"], "cmake": build["cmake"],
            "configure": build["configure"], "build": build["build"],
            "build_type": build["build_type"],
        })
        obj["runtime_build_artifact_sha256"] = sha_file(build_path)
    smoke_path = ART / "transport_smoke.json"
    if smoke_path.exists():
        smoke = json.loads(smoke_path.read_text())
        obj["transport_smoke"] = {
            "artifact_sha256": sha_file(smoke_path), "n": smoke["n"],
            "transport_ok": smoke["transport_ok"],
            "projected_cpu_hours_400": smoke["projected_cpu_hours_400"],
            "rows": smoke["rows"],
            "no_benchmark_outputs_read": smoke["no_benchmark_outputs_read"],
        }
        obj["token_context_feasibility"] = {
            "paper_feasible": obj["paper_token_budget"]["paper_feasible"],
            "smoke_transport_ok": smoke["transport_ok"],
            "max_prompt_tokens_observed": max((((r.get("usage") or {}).get("prompt_tokens") or r.get("server_log_total_tokens") or 0)) for r in smoke["rows"]),
            "max_total_tokens_observed": max((((r.get("usage") or {}).get("total_tokens") or r.get("server_log_total_tokens") or 0)) for r in smoke["rows"]),
            "context_tokens": DECODING["context_tokens"],
            "fits_context": all(((((r.get("usage") or {}).get("total_tokens") or r.get("server_log_total_tokens") or 0)) <= DECODING["context_tokens"]) for r in smoke["rows"]),
            "projected_cpu_hours_400": smoke["projected_cpu_hours_400"],
            "within_cpu_cap": smoke["projected_cpu_hours_400"] is not None and smoke["projected_cpu_hours_400"] <= RESOURCE_CAPS["cpu_hours"],
        }
    else:
        obj["transport_smoke"] = None
        obj["token_context_feasibility"] = {"status": "MISSING_BEFORE_THIS_FREEZE"}
    obj["deviations"] = [
        "D-R28-FREEZE-ORDER-01: an initial harness/freeze commit was made before the transport smoke because the local CMake dependency was missing; no benchmark inference or completed audit-frame artifact existed. The smoke/runtime/freeze ordering was corrected before registered measurement, and the deviation is preserved rather than erased.",
        "D-R28-ORACLE-SIGN-01: the first oracle-validation draft incorrectly schema-invalidated negative SOV balance, making OVERPAYMENT unreachable. Generation was stopped before any seed-frame artifact; both oracle implementations were corrected and the contract was re-frozen before restart.",
    ]
    write_json(out, obj)
    return obj
