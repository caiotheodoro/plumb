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
from typing import Any

from plumb_forge.generate import task as generate_task
from plumb_forge.schema import ExceptionType, Task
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


def seeds(tag: str = "v07-freeze") -> dict[str, Any]:
    """Resolve ``tag`` in git and apply the frozen seed rule.

    This function only reads repository metadata.  It does not create data or
    evidence and therefore is safe preparatory machinery; a real v0.7 seeds
    artifact may exist only after the freeze tag has been pushed.
    """
    commit = subprocess.check_output(["git", "rev-list", "-n", "1", tag], text=True).strip()
    out = seeds_for_commit(commit)
    out["tag"] = tag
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
    defaults to ``"0.7"`` and therefore refuses until issue #6 lands that
    generator mode; tests pass an existing cue version explicitly.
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


def validate_freeze_payload(payload: Mapping[str, Any]) -> list[str]:
    """Return validation errors for a proposed v0.7 freeze payload.

    The CLI uses this to fail closed.  A missing owner resource cap or pilot
    artifact is an error by design in this preparation branch.
    """
    errors: list[str] = []
    required = (
        "schema",
        "protocol_version",
        "benchmark_version",
        "seed_rule",
        "reserved_seeds",
        "sample_plan",
        "arms",
        "floors",
        "binding_floor_rule",
        "ceilings",
        "recipes",
        "ornith_source",
        "power_assumptions",
        "pre_registered_readings",
        "stop_rules_sha256",
        "resource_caps",
        "deviations",
    )
    for key in required:
        if key not in payload:
            errors.append(f"missing {key}")
    if payload.get("schema") != "plumb.v07_freeze/1":
        errors.append("schema must be plumb.v07_freeze/1")
    if payload.get("protocol_version") != "PLUMB-V07-CONFIRM":
        errors.append("protocol_version must be PLUMB-V07-CONFIRM")
    caps = payload.get("resource_caps")
    if not isinstance(caps, Mapping) or caps.get("instance_hours_cap") in (None, "", "OWNER_FILL"):
        errors.append("resource_caps.instance_hours_cap is an owner decision and is absent")
    ornith = payload.get("ornith_source")
    if not isinstance(ornith, Mapping) or not ornith.get("revision") or not ornith.get("sha256"):
        errors.append("ornith_source revision/sha256 are unavailable")
    return errors
