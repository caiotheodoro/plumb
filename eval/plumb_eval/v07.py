"""Pure preparation machinery for the PLUMB-V07-CONFIRM protocol.

Nothing in this module runs the v0.7 study.  Seed derivation, power
arithmetic and Ornith-spec redraws are deterministic functions so the freeze
text can name exact behaviour before any owner authorization, GPU, external
weight, or generator-v0.7 asset exists.
"""

from __future__ import annotations

import hashlib
import math
import random
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from plumb_forge.generate import task as generate_task
from plumb_forge.schema import ExceptionType, Task, Verdict
from plumb_forge.v06_spec import AUDIT_QUADRUPLES, DESIGN_QUADRUPLES, TRAIN_QUADRUPLE

# Generator seeds named in committed files, the R15 leak triples, and the
# v0.6 design/audit/train quadruples.  Re-grep before any real freeze; this
# constant is protocol input, not an editable implementation detail.
RESERVED = {
    7,
    303,
    304,
    404,
    777,
    4242,
    *range(5101, 5111),
    *range(5303, 5313),
    *range(5404, 5414),
    *(x for quad in DESIGN_QUADRUPLES for x in quad),
    *(x for quad in AUDIT_QUADRUPLES for x in quad),
    *TRAIN_QUADRUPLE,
}

# Fixed train-partition-only pilot streams.  They are committed before any
# pilot may run and are reserved so no later evaluation stream can equal them.
PILOT_SEEDS = {"main": 606007, "position": 606303, "cue": 606404}
RESERVED.update(PILOT_SEEDS.values())

PRIMARY_ARMS = ("tab-nopos", "text-hs-223", "text-blend-281")
SECONDARY_ARMS = (
    "text-blend-248",
    "text-blend-319",
    "text-hs-281",
    "text-hs-58",
    "text-ornith-58",
    "tab-pos",
)
FLOOR_NAMES = (
    "always_pass",
    "flag_all",
    "flag_high",
    "random_one",
    "context_only",
    "cues_position_fixed",
    "cues_position_fixed_plus_sub",
    "cues_position_blind",
    "train_constant",
    "stump",
)


def derive(label: str, commit: str, i: int) -> int:
    """Derive one non-negative 31-bit seed from the frozen commit."""
    h = hashlib.sha256(f"plumb-v07|{label}|{commit}|{i}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def seeds_for_commit(commit: str, reserved: Iterable[int] = RESERVED) -> dict[str, Any]:
    """The v0.7 seed rule for an already resolved commit.

    Evaluation triples are drawn until five triples contain no reserved seed.
    Training triples use index zero for each labelled stream.
    """
    reserved_set = set(reserved)
    out: dict[str, Any] = {"commit": commit, "eval": [], "train": {}}
    i = 0
    while len(out["eval"]) < 5:
        s = {k: derive(f"eval-{k}", commit, i) for k in ("main", "position", "cue")}
        if not (set(s.values()) & reserved_set):
            out["eval"].append(s)
        i += 1
    for name in ("tab", "text", "ornith-spec"):
        out["train"][name] = {
            k: derive(f"train-{name}-{k}", commit, 0) for k in ("main", "position", "cue")
        }
    return out


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def variance_of_difference(sigma_d2: float, n: int, sigma_s: float, k: int) -> float:
    """Variance of an estimated paired margin: task term plus seed term."""
    return sigma_d2 / n + (sigma_s**2) / k


def power_for_margin(
    *,
    sigma_d2: float = 0.2206,
    sigma_s: float = 0.0077,
    n: int,
    k: int,
    effect: float = 0.03,
    alpha: float = 0.025,
    family_size: int = 3,
) -> float:
    """One-sided normal power under the Bonferroni planning bound."""
    z_alpha = normal_quantile(1.0 - alpha / family_size)
    se = math.sqrt(variance_of_difference(sigma_d2, n, sigma_s, k))
    return normal_cdf(effect / se - z_alpha)


def normal_quantile(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's approximation).

    Pure-python and dependency-free; accurate enough for the power arithmetic
    this protocol prints.  The tests pin the protocol values, not this
    approximation's internals.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    # Coefficients in J. Acklam's rational approximation.
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def power_summary() -> dict[str, float]:
    """The power inputs and outputs the protocol draft is allowed to quote."""
    ci_lo, ci_hi = 0.0081, 0.0671
    se0 = (ci_hi - ci_lo) / (2 * 1.96)
    sigma_s = 0.0077
    k0, n0 = 10, 1000
    sigma_d2 = n0 * (se0**2 - sigma_s**2 / k0)
    sigma_d = math.sqrt(sigma_d2)
    return {
        "se0": se0,
        "sigma_d2": sigma_d2,
        "sigma_d": sigma_d,
        "power_text_k5": power_for_margin(sigma_d2=sigma_d2, sigma_s=sigma_s, n=5000, k=5),
        "power_tabular_k10": power_for_margin(sigma_d2=sigma_d2, sigma_s=sigma_s, n=5000, k=10),
        "power_text_k3": power_for_margin(sigma_d2=sigma_d2, sigma_s=sigma_s, n=5000, k=3),
        "power_one_file_k5": power_for_margin(sigma_d2=sigma_d2, sigma_s=sigma_s, n=1000, k=5),
        "mde_n5000_k5": (normal_quantile(1 - 0.025 / 3) + normal_quantile(0.90))
        * math.sqrt(variance_of_difference(sigma_d2, 5000, sigma_s, 5)),
    }


def _type_set(t: Task) -> list[ExceptionType]:
    return sorted({e.type for e in t.expected.exceptions}, key=lambda x: x.value)


def ornith_spec_tasks(
    ornith: Sequence[Task],
    seeds: Mapping[str, int],
    extra: int = 0,
    *,
    cue_version: str = "0.7",
    render_image: bool = False,
) -> list[Task]:
    """Re-draw caller-supplied Ornith specifications under v0.7 streams.

    The function deliberately accepts the specs rather than fetching a Hub
    dataset.  It preserves each spec's gold type set, difficulty, state and
    line-count rule; it does not preserve exact dollar figures.  ``cue_version``
    defaults to ``"0.7"``, the version-gated generator mode landing issue #6.
    """
    if not ornith:
        raise ValueError("at least one Ornith spec is required")
    rng = random.Random(seeds["main"])
    prng = random.Random(seeds["position"])
    crng = random.Random(seeds["cue"])
    pick = random.Random(f"plumb-v07-ornith-extra|{seeds['main']}")
    specs = list(ornith) + [ornith[i] for i in pick.choices(range(len(ornith)), k=extra)]
    out = []
    for spec in specs:
        types = _type_set(spec)
        dup = any(e.type is ExceptionType.DOUBLE_COUNT for e in spec.expected.exceptions)
        out.append(
            generate_task(
                rng,
                int(seeds["main"]),
                injections=types,
                difficulty=spec.difficulty,
                n_lines=len(spec.payapp.lines) - (1 if dup else 0),
                state=spec.context.state,
                position_rng=prng,
                position_seed=int(seeds["position"]),
                cue_rng=crng,
                cue_seed=int(seeds["cue"]),
                cue_version=cue_version,
                render_image=render_image,
            )
        )
    return out


# The stopping rule is a protocol object.  Its hash goes into the freeze so a
# later paraphrase is visible before any row exists.
STOP_RULES_TEXT = """Every registered run is attempted once. A model seed counts only if its training finished and it answered all 5,000 evaluation tasks. Seeds are never dropped for their score. If the registered instance-hour cap in freeze.json resource_caps is reached, the analysed set is the complete seeds, and the shortfall is logged as a dated deviation. If fewer than 3 seeds of a text arm finish, that arm is reported as incomplete and leaves the primary family only through a dated deviation; Holm is re-run on the remaining registered primary arms and the README says so."""

SEED_RULE_TEXT = """import hashlib, subprocess

RESERVED = {7, 777, 303, 304, 404, 4242, the v0.6 design/audit/train quadruple values, the R15 leak triples, and the committed v0.7 pilot triple}

def derive(label: str, commit: str, i: int) -> int:
    h = hashlib.sha256(f"plumb-v07|{label}|{commit}|{i}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF

def seeds(tag: str = "v07-freeze") -> dict:
    commit = subprocess.check_output(["git", "rev-list", "-n", "1", tag], text=True).strip()
    out, i = {"tag": tag, "commit": commit, "eval": [], "train": {}}, 0
    while len(out["eval"]) < 5:
        s = {k: derive(f"eval-{k}", commit, i) for k in ("main", "position", "cue")}
        if not (set(s.values()) & RESERVED):
            out["eval"].append(s)
        i += 1
    for name in ("tab", "text", "ornith-spec"):
        out["train"][name] = {k: derive(f"train-{name}-{k}", commit, 0)
                              for k in ("main", "position", "cue")}
    return out
"""

TEXT_RECIPE = {
    "method": "transformers+peft LoRA, bf16, CUDA",
    "base_model_repo": "Qwen/Qwen3-1.7B",
    # Observed from the mlx-community/Qwen3-1.7B-4bit card's base_model field;
    # the revision below is the upstream commit observed while preparing this
    # harness.  The freeze command still validates that it is explicit.
    "base_model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "base_model_license": "apache-2.0",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_layers": "last 16",
    "learning_rate": 1e-5,
    "epochs": 8,
    "batch_size": 4,
    "max_sequence_length": 2048,
    "decoding": {"greedy": True, "max_new_tokens": 300},
    "system_prompt_sha256": "18573db51fa4e90529645aa928ef733c78402332357c3582904d1aecd18d7a5d",
    "recipe_change_statement": "v0.7 text arms are bf16 CUDA transformers+peft arms, not Path A 4-bit MLX replications; rows are never pooled with Path A.",
}

ORNITH_SOURCE = {
    "repo": "caiotheodoro/plumb",
    "config": "train_ornith",
    "file": "data/train_ornith.jsonl",
    # Dataset revision and file digest observed from the public Hub metadata
    # while preparing the draft machinery.  They are pins, not measurements.
    "revision": "d45dcb8f7fead80af16316bc98b2a3edcde9f902",
    "sha256": "c1ca0f239790e79b46766f7a995e94abcbd6ec939d814deb22b268c8da695c0c",
    "n_tasks": 58,
}

ARM_SEED_COUNTS = {
    "tab-nopos": 10,
    "tab-pos": 10,
    "text-hs-223": 5,
    "text-blend-281": 5,
    "text-blend-248": 5,
    "text-blend-319": 5,
    "text-hs-281": 5,
    "text-hs-58": 5,
    "text-ornith-58": 5,
}

ROWS_SCHEMA = "plumb.v07_rows/1"
SEEDS_SCHEMA = "plumb.v07_seeds/1"
REPORT_SCHEMA = "plumb.v07_paired/1"
MANIFEST_SCHEMA = "plumb.v07_manifest/1"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_file(path) -> str:
    import pathlib
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def utcnow() -> str:
    from datetime import UTC, datetime
    return datetime.now(UTC).isoformat()


def working_tree_hash(root=None) -> str:
    """Hash tracked-file names and bytes; the same construction as v0.6."""
    import pathlib
    root = pathlib.Path(root or pathlib.Path(__file__).resolve().parents[2])
    files = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
    h = hashlib.sha256()
    for name in sorted(files):
        p = root / name
        if not p.is_file() or ".venv" in p.parts:
            continue
        h.update(name.encode() + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def draft_freeze_payload() -> dict[str, Any]:
    """A complete draft protocol surface with owner/run-time fields blank.

    This object is deliberately invalid as a freeze until the owner fills the
    resource cap and the pre-freeze pilot artifact exists.  It is machinery
    input, not a freeze and not evidence.
    """
    power = power_summary()
    return {
        "schema": "plumb.v07_freeze/1",
        "payload_status": "draft_owner_inputs_required",
        "protocol_version": "PLUMB-V07-CONFIRM",
        "benchmark_version": "0.7",
        "created_at_utc": None,
        "code_commit": None,
        "code_tree_sha256": None,
        "seed_rule": {
            "source_text": SEED_RULE_TEXT,
            "sha256": sha256_text(SEED_RULE_TEXT),
            "tag": "v07-freeze",
            "derivation_input": "annotated tag target commit",
        },
        "reserved_seeds": sorted(RESERVED),
        "pilot_seeds": dict(PILOT_SEEDS),
        "sample_plan": {
            "evaluation": {"files": 5, "tasks_per_file": 1000, "partition": "benchmark"},
            "train_tabular": {"tasks": 1000, "partition": "train"},
            "train_text_pool": {"tasks": 281, "partition": "train"},
            "ornith_spec_redraws": {"base": 58, "extra_with_replacement": 38, "materialized": 96},
            "model_seeds": dict(ARM_SEED_COUNTS),
        },
        "arms": {
            "primary": list(PRIMARY_ARMS),
            "secondary": list(SECONDARY_ARMS),
            "seed_counts": dict(ARM_SEED_COUNTS),
            "compositions": {
                "text-hs-223": {"hand_seeded_pool_prefix": 223},
                "text-blend-281": {"hand_seeded_pool_prefix": 223, "ornith_spec_prefix": 58},
                "text-blend-248": {"hand_seeded_pool_prefix": 223, "ornith_spec_prefix": 25},
                "text-blend-319": {"hand_seeded_pool_prefix": 223, "ornith_spec_prefix": 96},
                "text-hs-281": {"hand_seeded_pool_prefix": 281},
                "text-hs-58": {"hand_seeded_pool_prefix": 58},
                "text-ornith-58": {"ornith_spec_prefix": 58},
                "tab-nopos": {"train_file": "train-tab.jsonl", "architecture": "nopos"},
                "tab-pos": {"train_file": "train-tab.jsonl", "architecture": "pos"},
            },
        },
        "floors": list(FLOOR_NAMES),
        "binding_floor_rule": "highest pooled verdict accuracy on the five evaluation files; ties by pooled severity-weighted recall; computed by code",
        "ceilings": {"rule_program": "reported, never tested", "oracle": "reported, never tested"},
        "recipes": {
            "tabular": {"reference": "docs/DECISIONS.md R8 Decision 5", "implementations": ["eval/scripts/trained_baseline.py"]},
            "text": dict(TEXT_RECIPE),
        },
        "ornith_source": dict(ORNITH_SOURCE),
        "power_assumptions": {
            "inputs": {
                "tabular_margin_ci95": {"value": [0.0081, 0.0671], "artifact": "docs/TRAINED_BASELINE.json", "field": "cells[\"nopos|random|v0.3\"].verdict_accuracy_minus_best_cheap_floor_ci95"},
                "across_seed_sd_stand_in": {"value": 0.0077, "artifact": "docs/TRAINED_BASELINE.json", "field": "cells[\"nopos|random|v0.3\"].verdict_accuracy.sd"},
                "path_a_handseeded_ci95": {"value": [-0.010, 0.012], "artifact": "docs/PATH_A_PAIRED.json", "field": "vs_always_flag_verdict_accuracy.handseeded.ci95"},
            },
            "formula": "power = Phi(delta / sqrt(sigma_d2/n + sigma_s^2/k) - z(1-alpha/m))",
            "delta": 0.03,
            "alpha_one_sided": 0.025,
            "family_size": 3,
            "n": 5000,
            "k_text": 5,
            "k_tabular": 10,
            "sigma_d2": power["sigma_d2"],
            "sigma_d": power["sigma_d"],
            "se0": power["se0"],
            "power_text_k5": power["power_text_k5"],
            "power_tabular_k10": power["power_tabular_k10"],
            "minimum_detectable_effect_n5000_k5_power90": power["mde_n5000_k5"],
            "pilot_override_rule": "if pilot across-seed SD exceeds 0.0077, text k = ceil(5 * (sigma_pilot/0.0077)^2), capped at 10; n is never reduced",
            "pilot_readings": {"artifact": "artifacts/v07/pilot.json", "sha256": None, "parse_rate": None, "across_seed_sd_verdict_accuracy": None, "tasks_per_second": None},
        },
        "pre_registered_readings": [
            "at least one primary arm beats the binding floor iff Holm-adjusted one-sided p < 0.025 and the 95% two-level interval lower bound is > 0",
            "if no primary arm beats the binding floor, the registered negative sentence is the headline",
            "if stump or train_constant is binding, the leak or class prior is named as comparator",
            "if the held-out leak readout exceeds 0.10, not bounded is printed beside the headline",
            "rule_program and oracle ceilings are printed beside the headline and are never tested as arms",
        ],
        "stop_rules": STOP_RULES_TEXT,
        "stop_rules_sha256": sha256_text(STOP_RULES_TEXT),
        "resource_caps": {
            "instance_type": "g5.xlarge",
            "instance_hours_cap": None,
            "owner_fill_required": ["instance_hours_cap"],
            "price_usd_per_hour": None,
            "price_status": "not verified; no dollar figure may be stated without a committed billing artifact",
        },
        "deviations": [],
    }


def planned_text_seed_count(across_seed_sd: float) -> int:
    """Frozen pilot override: never reduce n; scale text seeds only upward."""
    if across_seed_sd <= 0.0077:
        return 5
    return min(10, math.ceil(5 * (across_seed_sd / 0.0077) ** 2))


def validate_pilot_artifact(obj: Mapping[str, Any]) -> list[str]:
    """Validation for the train-split pilot artifact required before freeze."""
    errors: list[str] = []
    if obj.get("schema") != "plumb.v07_pilot/1":
        errors.append("pilot schema must be plumb.v07_pilot/1")
    if obj.get("partition") != "train":
        errors.append("pilot partition must be train")
    if obj.get("seeds") != PILOT_SEEDS:
        errors.append("pilot seeds differ from the committed PILOT_SEEDS")
    numeric = {
        "parse_rate": (0.0, 1.0),
        "across_seed_sd_verdict_accuracy": (0.0, None),
        "tasks_per_second": (0.0, None),
    }
    for key, (lo, hi) in numeric.items():
        v = obj.get(key)
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            errors.append(f"pilot {key} is absent or non-finite")
            continue
        x = float(v)
        if x < lo or (hi is not None and x > hi):
            errors.append(f"pilot {key} is outside its valid range")
    if obj.get("training_seeds_completed") != [0, 1, 2]:
        errors.append("pilot requires exactly three completed training seeds [0, 1, 2]")
    prov = obj.get("provenance")
    if not isinstance(prov, Mapping):
        errors.append("pilot provenance object is required")
    else:
        for key in ("instance_type", "training_command", "evaluation_command", "completed_at_utc"):
            if not prov.get(key):
                errors.append(f"pilot provenance.{key} is required")
        if prov.get("instance_type") and prov.get("instance_type") != "g5.xlarge":
            errors.append("pilot provenance.instance_type must be g5.xlarge")
    return errors


def validate_freeze_payload(payload: Mapping[str, Any]) -> list[str]:
    """Return validation errors for a proposed v0.7 freeze payload.

    The CLI uses this to fail closed.  A missing owner resource cap or pilot
    reading is an error by design in this preparation branch.
    """
    errors: list[str] = []
    required = (
        "schema", "protocol_version", "benchmark_version", "created_at_utc", "code_commit",
        "code_tree_sha256", "seed_rule", "reserved_seeds", "sample_plan", "arms", "floors",
        "binding_floor_rule", "ceilings", "recipes", "ornith_source", "power_assumptions",
        "pre_registered_readings", "stop_rules_sha256", "resource_caps", "deviations",
    )
    for key in required:
        if key not in payload:
            errors.append(f"missing {key}")
    if payload.get("schema") != "plumb.v07_freeze/1":
        errors.append("schema must be plumb.v07_freeze/1")
    if payload.get("protocol_version") != "PLUMB-V07-CONFIRM":
        errors.append("protocol_version must be PLUMB-V07-CONFIRM")
    if payload.get("benchmark_version") != "0.7":
        errors.append("benchmark_version must be 0.7")
    for key in ("created_at_utc", "code_commit", "code_tree_sha256"):
        if not payload.get(key):
            errors.append(f"{key} must be filled by the freeze command")
    arms = payload.get("arms")
    if not isinstance(arms, Mapping):
        errors.append("arms must be an object")
    else:
        if tuple(arms.get("primary", ())) != PRIMARY_ARMS:
            errors.append("arms.primary differs from the registered family")
        if tuple(arms.get("secondary", ())) != SECONDARY_ARMS:
            errors.append("arms.secondary differs from the registered family")
        counts = arms.get("seed_counts")
        if not isinstance(counts, Mapping):
            errors.append("arms.seed_counts must be an object")
    if tuple(payload.get("floors", ())) != FLOOR_NAMES:
        errors.append("floors differ from the registered floor list")
    if sorted(payload.get("reserved_seeds", [])) != sorted(RESERVED):
        errors.append("reserved_seeds differ from the committed RESERVED set")
    seed_rule = payload.get("seed_rule")
    if not isinstance(seed_rule, Mapping) or seed_rule.get("sha256") != sha256_text(SEED_RULE_TEXT):
        errors.append("seed_rule sha256 does not match the frozen seed-rule text")
    elif seed_rule.get("source_text") != SEED_RULE_TEXT or seed_rule.get("tag") != "v07-freeze" or \
            seed_rule.get("derivation_input") != "annotated tag target commit":
        errors.append("seed_rule source/tag/derivation input differ from the frozen seed rule")
    plan = payload.get("sample_plan")
    if not isinstance(plan, Mapping):
        errors.append("sample_plan must be an object")
    else:
        ev = plan.get("evaluation", {})
        if ev.get("files") != 5 or ev.get("tasks_per_file") != 1000 or ev.get("partition") != "benchmark":
            errors.append("sample_plan.evaluation differs from 5 x 1000 benchmark tasks")
    caps = payload.get("resource_caps")
    if not isinstance(caps, Mapping):
        errors.append("resource_caps must be an object")
        errors.append("resource_caps.instance_hours_cap is an owner decision and is absent")
    else:
        if caps.get("instance_type") != "g5.xlarge":
            errors.append("resource_caps.instance_type must be g5.xlarge")
        cap = caps.get("instance_hours_cap")
        if cap in (None, "", "OWNER_FILL"):
            errors.append("resource_caps.instance_hours_cap is an owner decision and is absent")
        elif not isinstance(cap, (int, float)) or not math.isfinite(float(cap)) or float(cap) <= 0:
            errors.append("resource_caps.instance_hours_cap must be a positive finite number")
    ornith = payload.get("ornith_source")
    if not isinstance(ornith, Mapping) or not ornith.get("revision") or not ornith.get("sha256"):
        errors.append("ornith_source revision/sha256 are unavailable")
    elif any(ornith.get(k) != v for k, v in ORNITH_SOURCE.items()):
        errors.append("ornith_source differs from the pinned repository/revision/file digest")
    recipes = payload.get("recipes")
    text = recipes.get("text") if isinstance(recipes, Mapping) else None
    if not isinstance(text, Mapping):
        errors.append("recipes.text is absent")
    else:
        for key in ("base_model_repo", "base_model_revision", "base_model_license", "system_prompt_sha256"):
            if not text.get(key):
                errors.append(f"recipes.text.{key} is absent")
        for key, want in TEXT_RECIPE.items():
            if text.get(key) != want:
                errors.append(f"recipes.text.{key} differs from the frozen CUDA recipe")
    power = payload.get("power_assumptions")
    if not isinstance(power, Mapping):
        errors.append("power_assumptions must be an object")
    else:
        pilot = power.get("pilot_readings")
        if not isinstance(pilot, Mapping):
            errors.append("power_assumptions.pilot_readings is absent")
        else:
            for key in ("sha256", "parse_rate", "across_seed_sd_verdict_accuracy", "tasks_per_second"):
                if pilot.get(key) in (None, ""):
                    errors.append(f"pilot reading {key} is absent")
            sha = pilot.get("sha256")
            if isinstance(sha, str) and sha and (len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)):
                errors.append("pilot reading sha256 must be a lowercase hex sha256")
            pr = pilot.get("parse_rate")
            if isinstance(pr, (int, float)) and math.isfinite(float(pr)) and not 0.0 <= float(pr) <= 1.0:
                errors.append("pilot reading parse_rate is outside [0, 1]")
            for key in ("across_seed_sd_verdict_accuracy", "tasks_per_second"):
                val = pilot.get(key)
                if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) < 0.0:
                    errors.append(f"pilot reading {key} cannot be negative")
            sd = pilot.get("across_seed_sd_verdict_accuracy")
            if isinstance(sd, (int, float)) and math.isfinite(float(sd)) and isinstance(arms, Mapping):
                counts = arms.get("seed_counts")
                if isinstance(counts, Mapping):
                    want_text = planned_text_seed_count(float(sd))
                    for arm in tuple(PRIMARY_ARMS) + tuple(SECONDARY_ARMS):
                        want = 10 if arm.startswith("tab-") else want_text
                        if counts.get(arm) != want:
                            errors.append(f"arms.seed_counts.{arm} must be {want} under the pilot override")
                    sample_counts = payload.get("sample_plan", {}).get("model_seeds", {})
                    if sample_counts != dict(counts):
                        errors.append("sample_plan.model_seeds must match arms.seed_counts")
        for key in ("power_text_k5", "power_tabular_k10", "sigma_d2"):
            if not isinstance(power.get(key), (int, float)):
                errors.append(f"power_assumptions.{key} is absent or non-numeric")
    if payload.get("stop_rules_sha256") != sha256_text(STOP_RULES_TEXT):
        errors.append("stop_rules_sha256 does not match the frozen stopping-rule text")
    if payload.get("deviations") != []:
        errors.append("deviations must be empty at freeze; later deviations are dated decision entries")
    return errors


def complete_freeze_payload(payload: Mapping[str, Any], root=None) -> dict[str, Any]:
    """Fill machine-generated provenance fields; never fill owner decisions."""
    out = dict(payload)
    out["created_at_utc"] = utcnow()
    root = root or subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
    out["code_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    out["code_tree_sha256"] = working_tree_hash(root)
    out.pop("payload_status", None)
    return out


def validate_seeds_payload(obj: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if obj.get("schema") != SEEDS_SCHEMA:
        errors.append(f"schema must be {SEEDS_SCHEMA}")
    if obj.get("benchmark_version") != "0.7":
        errors.append("benchmark_version must be 0.7")
    if not obj.get("tag") or not obj.get("commit"):
        errors.append("tag and commit are required")
    if obj.get("seed_rule_sha256") != sha256_text(SEED_RULE_TEXT):
        errors.append("seed_rule_sha256 does not match the frozen seed-rule text")
    commit = obj.get("commit")
    if isinstance(commit, str) and commit and (len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit)):
        errors.append("commit must be a lowercase hex git commit SHA")
    ev = obj.get("eval")
    if not isinstance(ev, list) or len(ev) != 5:
        errors.append("exactly five evaluation seed triples are required")
    else:
        for tr in ev:
            if set(tr) != {"main", "position", "cue"} or not all(isinstance(x, int) for x in tr.values()):
                errors.append("evaluation triple shape is wrong")
            elif set(tr.values()) & RESERVED:
                errors.append("evaluation seed collides with RESERVED")
    train = obj.get("train")
    if not isinstance(train, Mapping) or set(train) != {"tab", "text", "ornith-spec"}:
        errors.append("train triples tab/text/ornith-spec are required")
    return errors


def seeds(tag: str = "v07-freeze") -> dict[str, Any]:
    """Resolve ``tag`` in git and apply the frozen seed rule.

    This function only reads repository metadata.  The CLI additionally refuses
    unless the annotated tag is visible on origin; no local lookalike tag is
    enough to create an evaluation seed artifact.
    """
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "rev-list", "-n", "1", tag], cwd=root, text=True).strip()
    out = seeds_for_commit(commit)
    out.update({
        "schema": SEEDS_SCHEMA,
        "benchmark_version": "0.7",
        "tag": tag,
        "seed_rule_sha256": sha256_text(SEED_RULE_TEXT),
        "files": {},
    })
    return out


def verify_pushed_annotated_tag(tag: str, root) -> str:
    """Resolve a pushed annotated tag exactly and return its target commit.

    Both the local and remote tag-object SHA must match, and both peeled
    targets must match.  All git commands are pinned to ``root`` so a caller's
    working directory cannot substitute a lookalike repository.
    """
    import pathlib
    root = pathlib.Path(root)
    ref = f"refs/tags/{tag}"
    try:
        kind = subprocess.check_output(
            ["git", "cat-file", "-t", ref], cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        local_object = subprocess.check_output(
            ["git", "rev-parse", ref], cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        commit = subprocess.check_output(
            ["git", "rev-list", "-n", "1", ref], cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot resolve local annotated tag {tag!r}") from exc
    if kind != "tag":
        raise ValueError(f"{tag!r} is not an annotated tag object")
    try:
        remote = subprocess.check_output(
            ["git", "ls-remote", "origin", ref, ref + "^{}"], cwd=root, text=True, stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot verify pushed tag {tag!r} on origin") from exc
    remote_object = None
    remote_peeled = None
    for line in remote.splitlines():
        sha, name = line.split("\t", 1)
        if name == ref:
            remote_object = sha
        if name == ref + "^{}":
            remote_peeled = sha
    if remote_object != local_object:
        raise ValueError(f"origin tag object for {tag!r} does not exactly match the local annotated tag object")
    if remote_peeled != commit:
        raise ValueError(f"origin does not show annotated tag {tag!r} peeling to {commit}")
    freeze_bytes_at_commit(commit, root)
    return commit


def freeze_bytes_at_commit(commit: str, root) -> bytes:
    """Return the freeze blob bytes recorded at the tag target commit."""
    try:
        return subprocess.check_output(
            ["git", "show", f"{commit}:artifacts/v07/freeze.json"],
            cwd=root, stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"tag target {commit} does not contain artifacts/v07/freeze.json") from exc


def authenticate_seed_artifact(
    freeze: Mapping[str, Any], seed_obj: Mapping[str, Any], root, *, freeze_bytes: bytes,
) -> str:
    """Authenticate a seeds artifact against the pushed freeze tag and blob.

    This is the downstream fail-closed boundary for data, floors and reports.
    It re-derives the immutable seed triples from the exact annotated tag
    target, rather than trusting integers or provenance strings in JSON.
    """
    errors = validate_freeze_payload(freeze) + validate_seeds_payload(seed_obj)
    if errors:
        raise ValueError("; ".join(errors))
    rule = freeze["seed_rule"]
    tag = rule["tag"]
    if seed_obj.get("tag") != tag:
        raise ValueError("seeds artifact tag differs from the freeze seed-rule tag")
    if seed_obj.get("seed_rule_sha256") != rule.get("sha256"):
        raise ValueError("seeds artifact seed-rule hash differs from the freeze")
    commit = verify_pushed_annotated_tag(tag, root)
    if seed_obj.get("commit") != commit:
        raise ValueError("seeds artifact commit differs from the verified pushed annotated tag target")
    derived = seeds_for_commit(commit)
    if seed_obj.get("eval") != derived["eval"] or seed_obj.get("train") != derived["train"]:
        raise ValueError("seeds artifact triples do not re-derive from the verified freeze tag")
    blob = freeze_bytes_at_commit(commit, root)
    if blob != freeze_bytes:
        raise ValueError("supplied freeze artifact bytes differ from the freeze blob at the verified tag target")
    return commit


def load_tasks_jsonl(path) -> list[Task]:
    import pathlib
    path = pathlib.Path(path)
    return [Task.model_validate_json(ln) for ln in path.read_text().splitlines() if ln.strip()]


def dump_tasks_jsonl(tasks: Sequence[Task], path) -> None:
    import pathlib
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")


def generate_data(
    seeds_payload: Mapping[str, Any],
    data_dir,
    ornith_specs: Sequence[Task],
    *,
    eval_n: int = 1000,
    train_tab_n: int = 1000,
    train_text_n: int = 281,
    render_image: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate the v0.7 train/evaluation files in memory, gate contamination,
    then write them.  This function is post-freeze machinery; the CLI refuses
    when no freeze artifact exists.  Tests use tiny explicit sizes in tmpdirs.
    """
    errors = validate_seeds_payload(seeds_payload)
    if errors:
        raise ValueError("invalid seeds payload: " + "; ".join(errors))
    if len(ornith_specs) != 58:
        raise ValueError("exactly 58 pinned Ornith source specs are required")
    from plumb_forge import contamination
    from plumb_forge.generate import benchmark_tasks

    data_dir = __import__("pathlib").Path(data_dir)
    trains: dict[str, list[Task]] = {}
    for name, n in (("tab", train_tab_n), ("text", train_text_n)):
        s = seeds_payload["train"][name]
        trains[name] = benchmark_tasks(
            int(s["main"]), n, int(s["position"]), partition="train",
            cue_seed=int(s["cue"]), cue_version="0.7", render_image=render_image)
    s = seeds_payload["train"]["ornith-spec"]
    trains["ornith-spec"] = ornith_spec_tasks(
        ornith_specs, s, extra=38, cue_version="0.7", render_image=render_image)
    evals = []
    for triple in seeds_payload["eval"]:
        evals.append(benchmark_tasks(
            int(triple["main"]), eval_n, int(triple["position"]), partition="benchmark",
            cue_seed=int(triple["cue"]), cue_version="0.7", render_image=render_image))

    contamination_rows = {}
    all_train = [t for rows in trains.values() for t in rows]
    for ei, ev in enumerate(evals):
        rep = contamination.report(all_train, ev)
        contamination_rows[f"train-all vs eval-{ei}"] = {
            "exact_overlap": rep["exact_overlap"], "near_duplicates": rep["near_duplicates"],
            "template_overlap": rep["template_overlap"], "n_train": rep["n_train"], "n_eval": rep["n_eval"],
        }
        if rep["exact_overlap"] or rep["near_duplicates"]:
            raise ValueError(f"contamination refusal for eval-{ei}: exact={rep['exact_overlap']} near={rep['near_duplicates']}")

    paths = {
        "train-tab": data_dir / "train-tab.jsonl",
        "train-text": data_dir / "train-text.jsonl",
        "ornith-spec": data_dir / "ornith-spec.jsonl",
    }
    for name, path in paths.items():
        dump_tasks_jsonl(trains[name.split("-", 1)[1] if name.startswith("train-") else "ornith-spec"], path)
    for i, rows in enumerate(evals):
        dump_tasks_jsonl(rows, data_dir / f"eval-{i}.jsonl")

    # Digests are recorded in the seeds artifact after generation.  They are
    # fingerprints of generated data, not measurements.
    from plumb_eval.floors import image_digest, signature_digest
    file_meta = {}
    for path in sorted(data_dir.glob("*.jsonl")):
        rows = load_tasks_jsonl(path)
        file_meta[path.name] = {
            "sha256": sha256_file(path),
            "n": len(rows),
            "signature_digest": signature_digest(rows),
            "image_digest": image_digest(rows),
        }
    out = dict(seeds_payload)
    out["files"] = file_meta
    out["contamination"] = {"clean": True, "pairs": contamination_rows}
    return out, file_meta


def write_text_arm_datasets(data_dir, out_root=None) -> dict[str, int]:
    """Materialize the frozen text-arm compositions as build_dataset inputs.

    Returns arm -> source task count.  This is deterministic data preparation;
    it performs no training.  `build_dataset` owns the train/valid split.
    """
    import pathlib

    from plumb_curriculum.textdata import build_dataset
    data_dir = pathlib.Path(data_dir)
    out_root = pathlib.Path(out_root or data_dir / "arms")
    hs = load_tasks_jsonl(data_dir / "train-text.jsonl")
    orn = load_tasks_jsonl(data_dir / "ornith-spec.jsonl")
    comp = {
        "text-hs-223": hs[:223],
        "text-blend-281": hs[:223] + orn[:58],
        "text-blend-248": hs[:223] + orn[:25],
        "text-blend-319": hs[:223] + orn[:96],
        "text-hs-281": hs[:281],
        "text-hs-58": hs[:58],
        "text-ornith-58": orn[:58],
    }
    counts = {}
    for arm, rows in comp.items():
        if not rows:
            raise ValueError(f"{arm}: empty composition")
        src = out_root / arm / "tasks.jsonl"
        dump_tasks_jsonl(rows, src)
        build_dataset(src, out_root / arm)
        counts[arm] = len(rows)
    return counts


def load_data_files(data_dir, seeds_payload: Mapping[str, Any] | None = None) -> dict[str, list[Task]]:
    """Load and authenticate v0.7 generated files.  Missing files or digest
    mismatch are hard errors; no partial measurement is constructed."""
    import pathlib

    from plumb_eval.floors import image_digest, signature_digest
    data_dir = pathlib.Path(data_dir)
    names = [f"eval-{i}.jsonl" for i in range(5)] + ["train-tab.jsonl", "train-text.jsonl", "ornith-spec.jsonl"]
    out: dict[str, list[Task]] = {}
    for name in names:
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"missing authenticated v0.7 data file {path}")
        rows = load_tasks_jsonl(path)
        if seeds_payload is not None:
            files_meta = seeds_payload.get("files", {})
            if set(files_meta) != set(names):
                raise ValueError("seeds artifact file digest key set differs from the registered v0.7 data files")
            meta = files_meta.get(name)
            if not meta:
                raise ValueError(f"seeds artifact has no digest entry for {name}")
            got = {
                "sha256": sha256_file(path), "n": len(rows),
                "signature_digest": signature_digest(rows), "image_digest": image_digest(rows),
            }
            if set(meta) != set(got):
                raise ValueError(f"{name} digest metadata key set differs from the registered digest fields")
            for key, want in meta.items():
                if got.get(key) != want:
                    raise ValueError(f"{name} {key} differs from seeds artifact")
        out[name] = rows
    return out


def task_ids_sha256(tasks: Sequence[Task]) -> str:
    return hashlib.sha256("\n".join(t.task_id for t in tasks).encode()).hexdigest()


def _verdict_from_row_spec(spec) -> Verdict | None:
    from plumb_forge.schema import Exception_, ExceptionType, Severity, Verdict
    if spec is None:
        return None
    if not isinstance(spec, list):
        raise ValueError("prediction row must be null or a list")
    excs = []
    for item in spec:
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("prediction exception must be [type, severity, line]")
        ty, sev, line = item
        excs.append(Exception_(type=ExceptionType(ty), severity=Severity(sev), line=str(line),
                               observed="", corrected="", citation="", correction=""))
    return Verdict(verdict="FLAG" if excs else "PASS", exceptions=excs)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_run_row(
    obj: Mapping[str, Any], *, arm: str, seed: int, tasks: Sequence[Task],
    file_meta: Mapping[str, Any] | None = None,
    seeds_sha256: str | None = None,
) -> list[str]:
    errors = []
    if obj.get("schema") != ROWS_SCHEMA:
        errors.append(f"schema must be {ROWS_SCHEMA}")
    if obj.get("arm") != arm:
        errors.append("arm field does not match its directory")
    if obj.get("seed") != seed:
        errors.append("seed field does not match its filename")
    if obj.get("benchmark_version") != "0.7":
        errors.append("benchmark_version must be 0.7")
    if obj.get("task_ids_sha256") != task_ids_sha256(tasks):
        errors.append("task_ids_sha256 does not match the authenticated evaluation files")
    raw_name = obj.get("raw_completions_file")
    if not isinstance(raw_name, str) or not raw_name or raw_name.endswith("/") or "\\" in raw_name:
        errors.append("raw_completions_file is required")
    elif raw_name.startswith("/") or any(part in ("", ".", "..") for part in raw_name.split("/")):
        errors.append("raw_completions_file must be a safe relative archive path")
    if not _is_sha256(obj.get("raw_completions_sha256")):
        errors.append("raw_completions_sha256 is required and must be a lowercase hex sha256")
    pred = obj.get("pred")
    if not isinstance(pred, list) or len(pred) != len(tasks):
        errors.append("pred must be one entry per evaluation task")
    else:
        for i, spec in enumerate(pred):
            try:
                _verdict_from_row_spec(spec)
            except Exception as exc:
                errors.append(f"pred[{i}] invalid: {exc}")
                break
    if file_meta is not None:
        evals = obj.get("eval_files")
        if not isinstance(evals, list) or len(evals) != 5:
            errors.append("eval_files must record exactly the five authenticated evaluation files")
        else:
            for i, rec in enumerate(evals):
                name = f"eval-{i}.jsonl"
                want = file_meta.get(name, {})
                if not isinstance(rec, Mapping):
                    errors.append(f"eval_files[{i}] must be an object")
                    continue
                import pathlib
                if pathlib.PurePosixPath(str(rec.get("path"))).name != name:
                    errors.append(f"eval_files[{i}] is not {name}")
                if rec.get("sha256") != want.get("sha256") or rec.get("n") != want.get("n"):
                    errors.append(f"eval_files[{i}] digest/count differs from the authenticated seeds artifact")
        if arm.startswith("tab-"):
            training = obj.get("training")
            if not isinstance(training, Mapping):
                errors.append("tabular rows require training provenance")
            else:
                want_train = file_meta.get("train-tab.jsonl", {})
                if training.get("train_file") != "train-tab.jsonl":
                    errors.append("training.train_file must be train-tab.jsonl")
                if training.get("train_file_sha256") != want_train.get("sha256"):
                    errors.append("training.train_file_sha256 differs from the authenticated seeds artifact")
                if not _is_sha256(training.get("seeds_sha256")):
                    errors.append("training.seeds_sha256 is required")
                elif seeds_sha256 is not None and training.get("seeds_sha256") != seeds_sha256:
                    errors.append("training.seeds_sha256 differs from the authenticated seeds artifact")
                if training.get("arch") != arm.removeprefix("tab-"):
                    errors.append("training.arch does not match the tabular arm architecture")
        else:
            if obj.get("base_repo") != TEXT_RECIPE["base_model_repo"]:
                errors.append("text row base_repo differs from the frozen recipe")
            if obj.get("base_revision") != TEXT_RECIPE["base_model_revision"]:
                errors.append("text row base_revision differs from the frozen recipe")
            if not obj.get("adapter"):
                errors.append("text row adapter provenance is required")
            recipe = obj.get("recipe")
            if not isinstance(recipe, Mapping) or recipe.get("decoding") != "greedy" or \
                    recipe.get("max_new_tokens") != 300 or \
                    recipe.get("system_prompt_sha256") != TEXT_RECIPE["system_prompt_sha256"]:
                errors.append("text row evaluation recipe provenance differs from the frozen recipe")
    return errors


def _seed_deviation_logged(decisions_text: str, arm: str, seed: int) -> bool:
    """Conservative text check for a dated decision naming arm and seed."""
    import re
    if arm not in decisions_text:
        return False
    pat = rf"(?:{re.escape(arm)}[\s\S]{{0,500}}seed[ -]?{seed}\b|seed[ -]?{seed}\b[\s\S]{{0,500}}{re.escape(arm)})"
    return re.search(pat, decisions_text, flags=re.IGNORECASE) is not None


def _arm_incomplete_logged(decisions_text: str, arm: str) -> bool:
    import re
    pat = rf"{re.escape(arm)}[\s\S]{{0,500}}incomplete|incomplete[\s\S]{{0,500}}{re.escape(arm)}"
    return re.search(pat, decisions_text, flags=re.IGNORECASE) is not None


def validate_tabular_training_metadata(
    obj: Mapping[str, Any], *, arm: str, file_meta: Mapping[str, Any], seeds_sha256: str | None,
) -> list[str]:
    """Validate the sidecar training metadata emitted by --train-file mode."""
    errors: list[str] = []
    if not isinstance(obj, Mapping):
        return ["training metadata must be an object"]
    if obj.get("arm") != arm:
        errors.append("training metadata arm does not match its directory")
    if obj.get("arch") != arm.removeprefix("tab-"):
        errors.append("training metadata arch does not match the tabular arm")
    if obj.get("train_file") != "train-tab.jsonl":
        errors.append("training metadata train_file must be train-tab.jsonl")
    if obj.get("train_file_sha256") != file_meta.get("train-tab.jsonl", {}).get("sha256"):
        errors.append("training metadata train_file_sha256 differs from the authenticated seeds artifact")
    if seeds_sha256 is not None and obj.get("seeds_sha256") != seeds_sha256:
        errors.append("training metadata seeds_sha256 differs from the authenticated seeds artifact")
    evals = obj.get("eval_files")
    if not isinstance(evals, list) or len(evals) != 5:
        errors.append("training metadata must record exactly five evaluation files")
    else:
        import pathlib
        for i, rec in enumerate(evals):
            name = f"eval-{i}.jsonl"
            want = file_meta.get(name, {})
            if not isinstance(rec, Mapping) or pathlib.PurePosixPath(str(rec.get("path"))).name != name or \
                    rec.get("sha256") != want.get("sha256") or rec.get("n") != want.get("n"):
                errors.append(f"training metadata eval_files[{i}] differs from the authenticated seeds artifact")
    if not isinstance(obj.get("runs"), list) or not obj.get("runs"):
        errors.append("training metadata runs must be a nonempty list")
    return errors


def load_registered_rows(rows_root, freeze: Mapping[str, Any], tasks: Sequence[Task],
                         *, decisions_text: str | None = None, return_meta: bool = False,
                         file_meta: Mapping[str, Any] | None = None,
                         seeds_sha256: str | None = None):
    """Load complete registered rows or fail.

    The freeze payload itself starts with ``deviations: []``.  Post-freeze
    shortfalls are therefore authenticated against the append-only decisions
    text supplied by the CLI, not by editing the freeze artifact.  A missing
    seed is accepted only when that text names both its arm and seed.  A text
    arm below three complete seeds is omitted only when the text explicitly
    calls that arm incomplete; otherwise the report refuses to run.
    """
    import json
    import pathlib
    rows_root = pathlib.Path(rows_root)
    counts = freeze.get("arms", {}).get("seed_counts", ARM_SEED_COUNTS)
    decisions = decisions_text if decisions_text is not None else "\n".join(str(x) for x in freeze.get("deviations", []))
    out: dict[str, list[dict]] = {}
    meta: dict[str, Any] = {"logged_missing": [], "incomplete_arms": []}
    registered = set(PRIMARY_ARMS) | set(SECONDARY_ARMS)
    if rows_root.exists():
        for arm_dir in rows_root.iterdir():
            if not arm_dir.is_dir():
                raise ValueError(f"unregistered non-directory entry in rows root: {arm_dir}")
            if arm_dir.name not in registered:
                raise ValueError(f"unregistered arm directory in rows root: {arm_dir}")
            allowed = {f"seed{i}.json" for i in range(int(counts[arm_dir.name]))} | {"_training.json"}
            for file in arm_dir.glob("*.json"):
                if file.name not in allowed:
                    raise ValueError(f"unregistered row/training file in {arm_dir}: {file.name}")
    for arm in tuple(PRIMARY_ARMS) + tuple(SECONDARY_ARMS):
        got = []
        if arm.startswith("tab-") and file_meta is not None:
            training_path = rows_root / arm / "_training.json"
            if not training_path.exists():
                raise FileNotFoundError(f"missing authenticated tabular training metadata: {training_path}")
            training_errors = validate_tabular_training_metadata(
                json.loads(training_path.read_text()), arm=arm, file_meta=file_meta, seeds_sha256=seeds_sha256,
            )
            if training_errors:
                raise ValueError(f"{training_path}: " + "; ".join(training_errors))
        for seed in range(int(counts[arm])):
            path = rows_root / arm / f"seed{seed}.json"
            if not path.exists():
                if not _seed_deviation_logged(decisions, arm, seed):
                    raise FileNotFoundError(
                        f"missing registered run {arm} seed {seed}: {path}; no dated deviation names it"
                    )
                meta["logged_missing"].append({"arm": arm, "seed": seed})
                continue
            obj = json.loads(path.read_text())
            errors = validate_run_row(
                obj, arm=arm, seed=seed, tasks=tasks, file_meta=file_meta, seeds_sha256=seeds_sha256,
            )
            if errors:
                raise ValueError(f"{path}: " + "; ".join(errors))
            got.append(obj)
        minimum = 1 if arm.startswith("tab-") else 3
        if len(got) < minimum:
            if len(got) < 3 and not arm.startswith("tab-") and _arm_incomplete_logged(decisions, arm):
                meta["incomplete_arms"].append(arm)
                continue
            raise ValueError(f"{arm}: only {len(got)} complete seeds; incomplete arm requires a dated deviation")
        out[arm] = sorted(got, key=lambda x: x["seed"])
    authenticate_raw_evidence(rows_root, tasks)
    return (out, meta) if return_meta else out


def _raw_member_matches(member_name: str, row_name: str) -> bool:
    if "/" in row_name:
        return member_name == row_name
    return member_name.rsplit("/", 1)[-1] == row_name


def _validate_raw_stream(stream, expected_sha256: str, tasks: Sequence[Task], label: str) -> list[str]:
    import json
    errors: list[str] = []
    h = hashlib.sha256()
    ids: list[str] = []
    for line_no, line in enumerate(stream, 1):
        h.update(line)
        try:
            obj = json.loads(line)
        except Exception as exc:
            errors.append(f"{label}: raw completion line {line_no} is not JSON: {exc}")
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("task_id"), str) or not isinstance(obj.get("raw_completion"), str):
            errors.append(f"{label}: raw completion line {line_no} lacks string task_id/raw_completion")
            continue
        ids.append(obj["task_id"])
    if h.hexdigest() != expected_sha256:
        errors.append(f"{label}: raw_completions_sha256 does not match the archived bytes")
    want_ids = [t.task_id for t in tasks]
    if ids != want_ids:
        errors.append(f"{label}: archived raw task ids do not exactly match the authenticated evaluation tasks")
    return errors


def authenticate_raw_evidence(rows_root, tasks: Sequence[Task]) -> None:
    """Require every present row to link to exact archived raw output bytes.

    Archives are the only generation-side evidence admitted by the report path.
    A row file cannot merely name a digest: the named member must exist in one
    raw tar.xz archive, hash exactly, and contain one raw completion per
    authenticated evaluation task in task order.
    """
    import json
    import pathlib
    import tarfile
    rows_root = pathlib.Path(rows_root)
    raw_dir = rows_root.parent / "raw"
    archives = sorted(raw_dir.glob("*.tar.xz"))
    if not archives:
        raise ValueError("no raw-completion tar.xz archive exists")
    members: dict[str, list[tuple[pathlib.Path, tarfile.TarInfo]]] = {}
    open_archives = []
    try:
        for archive in archives:
            try:
                tf = tarfile.open(archive, mode="r:xz")
            except Exception as exc:
                raise ValueError(f"raw archive {archive} cannot be opened as tar.xz: {exc}") from exc
            open_archives.append((archive, tf))
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                members.setdefault(name, []).append((archive, member))
        errors: list[str] = []
        row_files = sorted(rows_root.glob("*/*.json"))
        if not row_files:
            raise ValueError("no row files exist to link to raw-completion evidence")
        for row_path in row_files:
            if row_path.name == "_training.json":
                continue
            obj = json.loads(row_path.read_text())
            row_name = obj.get("raw_completions_file")
            if not isinstance(row_name, str):
                errors.append(f"{row_path}: raw_completions_file is absent")
                continue
            matches: list[tuple[str, pathlib.Path, tarfile.TarInfo]] = []
            for member_name, entries in members.items():
                if _raw_member_matches(member_name, row_name):
                    matches.extend((member_name, archive, member) for archive, member in entries)
            if len(matches) != 1:
                errors.append(f"{row_path}: raw completion {row_name!r} has {len(matches)} archive members, exactly one required")
                continue
            member_name, archive, member = matches[0]
            tf = dict(open_archives)[archive]
            stream = tf.extractfile(member)
            if stream is None:
                errors.append(f"{row_path}: cannot extract {member_name} from {archive}")
                continue
            label = f"{row_path}:{member_name}"
            errors.extend(_validate_raw_stream(
                stream, str(obj.get("raw_completions_sha256")), tasks, label,
            ))
        if errors:
            raise ValueError("; ".join(errors))
    finally:
        for _archive, tf in open_archives:
            tf.close()


def build_manifest(rows_root) -> dict[str, Any]:
    """Manifest of row files and raw-completion archives under docs/artifacts/v07."""
    import pathlib
    rows_root = pathlib.Path(rows_root)
    base = rows_root.parent
    files = {}
    for path in sorted(rows_root.glob("*/*.json")) + sorted(base.glob("raw/*.tar.xz")):
        rel = path.relative_to(base).as_posix()
        files[rel] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {"schema": MANIFEST_SCHEMA, "benchmark_version": "0.7", "files": files}


def verify_manifest(manifest_path, rows_root) -> list[str]:
    """Verify exact manifest coverage in both directions.

    The expected key set is never silently rebuilt around deletions: keys in
    the committed manifest and keys present on disk must be identical, and
    each entry's digest and byte count must match exactly.  At least one raw
    archive is mandatory even before row-level member authentication runs.
    """
    import json
    import pathlib
    manifest_path = pathlib.Path(manifest_path)
    errors: list[str] = []
    if not manifest_path.exists():
        return [f"missing manifest {manifest_path}"]
    obj = json.loads(manifest_path.read_text())
    if obj.get("schema") != MANIFEST_SCHEMA:
        errors.append("manifest schema is wrong")
    if obj.get("benchmark_version") != "0.7":
        errors.append("manifest benchmark_version must be 0.7")
    want = build_manifest(rows_root)["files"]
    got = obj.get("files", {})
    if not isinstance(got, dict):
        return errors + ["manifest files must be an object"]
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    if missing:
        errors.append("manifest is missing present evidence keys: " + ", ".join(missing))
    if extra:
        errors.append("manifest contains keys absent on disk: " + ", ".join(extra))
    if not any(k.startswith("raw/") and k.endswith(".tar.xz") for k in want):
        errors.append("at least one raw-completion archive is required")
    for rel in sorted(set(want) & set(got)):
        meta = got[rel]
        if not isinstance(meta, dict) or set(meta) != {"sha256", "bytes"}:
            errors.append(f"manifest metadata keys are wrong for {rel}")
            continue
        if meta["sha256"] != want[rel]["sha256"] or meta["bytes"] != want[rel]["bytes"]:
            errors.append(f"manifest digest/size missing or stale for {rel}")
    return errors


def train_constant_predictor(train: Sequence[Task]):
    from plumb_eval import controls
    types = controls.best_constants(list(train), sizes=(3,))[3]["types"]
    verdict = controls.constant(types)

    def predict(task: Task) -> Verdict:
        return verdict
    predict.types = types  # type: ignore[attr-defined]
    return predict


def stump_predictor(train: Sequence[Task]):
    """Fit the registered single-field threshold on train only.

    The candidate classes are the two R15 leak-audit classes.  Selection is by
    train verdict accuracy, tie-broken by train severity-weighted recall; the
    fitted object records the selection so no post-evaluation choice exists.
    """
    import numpy as np
    from plumb_forge.schema import ExceptionType
    from plumb_forge.score import score_predictions, summarize

    from plumb_eval import cuetwin, leak
    from plumb_eval.floors import _bare, _verdict
    x = {name: np.array([f(t) for t in train], dtype=float) for name, f in cuetwin._FIELDS.items()}
    candidates = []
    for cls in (ExceptionType.CO_EXCEEDED, ExceptionType.WAIVER_MISSING):
        y = np.array([any(e.type is cls for e in t.expected.exceptions) for t in train], dtype=bool)
        rule = leak.fit_stump(x, y)
        if rule["field"] is None:
            continue
        def make(rule=rule, cls=cls):
            def predict(task: Task) -> Verdict:
                v = float(cuetwin._FIELDS[rule["field"]](task))
                fire = v > rule["cut"] if rule["direction"] == ">" else v <= rule["cut"]
                return _verdict([_bare(cls)] if fire else [])
            return predict
        pred = make()
        rows = [score_predictions(t.expected, pred(t)) for t in train]
        s = summarize(rows)
        candidates.append((s["verdict_accuracy"], s["severity_weighted_recall"], cls.value, rule, pred))
    if not candidates:
        raise ValueError("no stump candidate could be fitted on train")
    candidates.sort(key=lambda z: (z[0], z[1], z[2]), reverse=True)
    acc, sw, cls, rule, pred = candidates[0]
    pred.rule = dict(rule)
    pred.rule["class"] = cls
    pred.rule["train_verdict_accuracy"] = acc
    return pred


def floor_predictors(train: Sequence[Task]):
    from plumb_eval import floors as F
    preds = {name: F.predictors(0)[name] for name in FLOOR_NAMES[:8]}
    preds["train_constant"] = train_constant_predictor(train)
    preds["stump"] = stump_predictor(train)
    return preds


def _round_metrics(summary: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("severity_weighted_recall", "high_recall", "precision", "false_positives_per_task",
            "corrected_figure_exact_match", "verdict_accuracy", "flag_rate", "parse_rate")
    return {k: (None if summary.get(k) is None else round(float(summary[k]), 6)) for k in keys}


def analyze(tasks_by_file: Mapping[str, Sequence[Task]], train_tasks: Sequence[Task],
            runs: Mapping[str, list[dict]], *, resamples: int = 10_000, seed: int = 11,
            incomplete_arms: Sequence[str] = ()) -> dict[str, Any]:
    """Compute the registered v0.7 report from authenticated tasks and rows."""
    import numpy as np
    from plumb_forge.score import score_predictions, summarize, verdict_correct
    from plumb_forge.stats import holm, two_level_bootstrap

    from plumb_eval import leak, lmrow, priced

    eval_names = [f"eval-{i}.jsonl" for i in range(5)]
    all_tasks = [t for name in eval_names for t in tasks_by_file[name]]
    strata = np.array([i for i, name in enumerate(eval_names) for _ in tasks_by_file[name]])
    preds = floor_predictors(train_tasks)
    floor_rows: dict[str, list[dict]] = {}
    floor_summaries = {}
    floor_verdict = {}
    for name, pred in preds.items():
        rows = [score_predictions(t.expected, pred(t)) for t in all_tasks]
        floor_rows[name] = rows
        floor_summaries[name] = _round_metrics(summarize(rows))
        floor_verdict[name] = np.array([verdict_correct(r) for r in rows], dtype=float)
    binding = max(FLOOR_NAMES, key=lambda k: (floor_summaries[k]["verdict_accuracy"], floor_summaries[k]["severity_weighted_recall"]))
    priced_out: dict[str, Any] = {
        "binding_floor": binding,
        "inputs": priced.INPUTS,
        "rows": {
            binding: priced.summarize_priced([
                priced._task_priced_row(t, preds[binding](t)) for t in all_tasks
            ])
        },
    }

    ceilings = {}
    for name, p in (("rule_program", [lmrow.rule_predict(t) for t in all_tasks]),
                    ("oracle", [t.expected for t in all_tasks])):
        ceilings[name] = _round_metrics(summarize([
            score_predictions(t.expected, pred) for t, pred in zip(all_tasks, p, strict=True)
        ]))
        priced_out["rows"][name] = priced.summarize_priced([
            priced._task_priced_row(t, pred) for t, pred in zip(all_tasks, p, strict=True)
        ])

    arm_blocks: dict[str, Any] = {}
    contrasts: dict[str, Any] = {}
    for arm, row_objs in runs.items():
        cells = []
        seed_summaries = []
        seed_margins = []
        for obj in row_objs:
            parsed = [_verdict_from_row_spec(x) for x in obj["pred"]]
            rows = [score_predictions(t.expected, p) for t, p in zip(all_tasks, parsed, strict=True)]
            arr = np.array([verdict_correct(r) for r in rows], dtype=float)
            cells.append(arr)
            seed_summaries.append({"seed": obj["seed"], **_round_metrics(summarize(rows))})
            seed_margins.append(float(arr.mean() - floor_verdict[binding].mean()))
        cell_arr = np.array(cells)
        draws = two_level_bootstrap(cell_arr, floor_verdict[binding], resamples=resamples, seed=seed, strata=strata)
        point = float(cell_arr.mean() - floor_verdict[binding].mean())
        contrasts[arm] = {
            "verdict_accuracy_minus_binding_floor": point,
            "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "p_one_sided": float((draws <= 0).mean()),
            "resamples": resamples,
            "bootstrap_seed": seed,
            "margin_over_across_seed_sd": (point / float(np.std(seed_margins, ddof=1))) if len(seed_margins) > 1 and float(np.std(seed_margins, ddof=1)) > 1e-15 else None,
        }
        pooled_rows = []
        priced_seed_rows = []
        for obj in row_objs:
            parsed = [_verdict_from_row_spec(x) for x in obj["pred"]]
            pooled_rows.extend([score_predictions(t.expected, p) for t, p in zip(all_tasks, parsed, strict=True)])
            priced_seed_rows.append([priced._task_priced_row(t, p) for t, p in zip(all_tasks, parsed, strict=True)])
        priced_out["rows"][arm] = priced.summarize_priced(priced.mean_seed_rows(priced_seed_rows))
        arm_blocks[arm] = {
            "n_seeds": len(row_objs),
            "pooled_over_seed_mean_tasks": _round_metrics(summarize(pooled_rows)),
            "per_seed": seed_summaries,
            "across_seed_verdict_margin_sd": float(np.std(seed_margins, ddof=1)) if len(seed_margins) > 1 else None,
        }
    primary_p = {a: contrasts[a]["p_one_sided"] for a in PRIMARY_ARMS if a in contrasts}
    secondary_p = {a: contrasts[a]["p_one_sided"] for a in SECONDARY_ARMS if a in contrasts}
    holm_primary = holm(primary_p)
    holm_secondary = holm(secondary_p)
    decisions = {}
    for arm in PRIMARY_ARMS:
        if arm not in contrasts:
            continue
        c = contrasts[arm]
        decisions[arm] = bool(holm_primary.get(arm, 1.0) < 0.025 and c["ci95"][0] > 0)

    feature_tables = []
    for _i, name in enumerate(eval_names):
        rows = list(tasks_by_file[name])
        first = rows[0]
        feature_tables.append(leak.features(rows, (int(first.seed), int(first.position_seed), int(first.cue_seed))))
    leak_block = leak.version_block(feature_tables)
    leak_upper = {c: b["held_out_leave_one_seed_out"]["t_interval_95"][1]
                  for c, b in leak_block["classes"].items()}
    leak_out = {"bound": leak.BOUND, "held_out_interval_upper_end": leak_upper,
                "bounded": all(v <= leak.BOUND for v in leak_upper.values()), "block": leak_block}

    available_primary = [a for a in PRIMARY_ARMS if a in contrasts]
    closest = min(available_primary, key=lambda a: contrasts[a]["p_one_sided"]) if available_primary else None
    return {
        "schema": REPORT_SCHEMA,
        "protocol_version": "PLUMB-V07-CONFIRM",
        "benchmark_version": "0.7",
        "unit": "task, paired; model seed outer level; generator seed stratum",
        "binding_floor": binding,
        "floors": floor_summaries,
        "ceilings": ceilings,
        "arms": arm_blocks,
        "contrasts": contrasts,
        "holm_primary": holm_primary,
        "holm_secondary": holm_secondary,
        "primary_decision_beats_floor": decisions,
        "incomplete_arms": sorted(incomplete_arms),
        "priced": priced_out,
        "reading": "at_least_one_primary_arm_beats_floor" if any(decisions.values()) else "no_primary_arm_beats_floor",
        "negative_result_template_fields": {"floor": binding, "closest_arm": closest},
        "leak": leak_out,
    }


def validate_report(obj: Mapping[str, Any], freeze: Mapping[str, Any]) -> list[str]:
    errors = []
    if obj.get("schema") != REPORT_SCHEMA:
        errors.append(f"schema must be {REPORT_SCHEMA}")
    if obj.get("binding_floor") not in FLOOR_NAMES:
        errors.append("binding floor is not a registered floor")
    incomplete = set(obj.get("incomplete_arms", ()))
    expected_primary = tuple(a for a in freeze.get("arms", {}).get("primary", ()) if a not in incomplete)
    if tuple(obj.get("holm_primary", {}).keys()) != expected_primary:
        errors.append("holm_primary family differs from freeze arms.primary after logged incomplete arms")
    return errors
