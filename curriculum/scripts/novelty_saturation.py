"""Offline novelty-saturation measurement for issue #1 (R54).

This script is model-free. It reconstructs deterministic generator/proposal
objects, measures legacy type-vs-content rejection attribution, evaluates the
preregistered candidate metrics and duplicate controls, and writes a byte
-reproducible JSON artifact. It never trains, evaluates a model, calls an
endpoint, performs OCR, or reruns the N=18 cell.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from plumb_forge.contamination import (
    plant_composite_copy,
    plant_noise_padded_copy,
    plant_one_cent_copy,
    plant_zero_padded_copy,
    signature_of,
)
from plumb_forge.generate import task as forge_task
from plumb_forge.schema import HISTORICAL_EXCEPTION_TYPES, ExceptionType, Task

from plumb_curriculum.buffer import BufferEntry, TaskBuffer
from plumb_curriculum.deployment import DeploymentProfile, difficulty_bin
from plumb_curriculum.proposer import MockProposer
from plumb_curriculum.schema import Proposal

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "docs" / "artifacts" / "novelty_saturation"
ORNITH58 = ART_DIR / "train_ornith58.upstream.jsonl"
HANDSEEDED223 = ART_DIR / "train_handseeded223.upstream.jsonl"
OUT = ART_DIR / "NOVELTY_SATURATION.json"
FLOOR = 0.3
SIM_TRIGGER = 1.0 - FLOOR
CANDIDATES = (
    "legacy_max_type_content",
    "content_all",
    "type_weighted_content",
    "numeric_shingles",
    "numeric_money_guard",
)
UNIFORM_SEED0 = 920_000
COLLAPSED_SEED0 = 960_000
GROW_SEED0 = 1_040_000


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def render_noimage(proposal: Proposal) -> Task | None:
    rng = random.Random(proposal.seed)
    try:
        return forge_task(
            rng,
            proposal.seed,
            injections=proposal.injections,
            difficulty=proposal.difficulty,
            n_lines=proposal.n_lines,
            n_decoy=proposal.n_decoy,
            state=proposal.state or None,
            render_image=False,
        )
    except RuntimeError:
        return None


def load_tasks(path: Path) -> list[Task]:
    return [Task.model_validate_json(x) for x in path.read_text().splitlines() if x.strip()]


def entry_for(proposal: Proposal) -> BufferEntry | None:
    task = render_noimage(proposal)
    if task is None:
        return None
    return BufferEntry(proposal=proposal, task=task)


def uniform_mock_entries(n: int, seed0: int = UNIFORM_SEED0) -> list[BufferEntry]:
    """First n valid unique uniform-mock proposals, with no novelty floor."""
    proposer = MockProposer()
    out: list[BufferEntry] = []
    seen: set[str] = set()
    seed = seed0
    while len(out) < n:
        proposal = proposer.propose([], [], seed=seed)
        seed += 1
        entry = entry_for(proposal)
        if entry is not None and entry.task.signature not in seen:
            seen.add(entry.task.signature)
            out.append(entry)
    return out


def collapsed_naive_entries(n: int, seed0: int = COLLAPSED_SEED0) -> list[BufferEntry]:
    """A deterministic naive lattice stress fixture matching the blog mix.

    The historical live-proposer rows are absent. This is not those rows: it
    is a reproducible stress object with 0% PASS and as close as integer rows
    allow to 66% two-injection / 34% single-injection proposals.
    """
    n_two = round(n * 0.66)
    counts = [2] * n_two + [1] * (n - n_two)
    order_rng = random.Random(seed0 - 1)
    order_rng.shuffle(counts)
    out: list[BufferEntry] = []
    seen: set[str] = set()
    for i in range(n):
        seed = seed0 + i
        rng = random.Random(seed)
        k = counts[i]
        types = list(HISTORICAL_EXCEPTION_TYPES)
        rng.shuffle(types)
        proposal = Proposal(
            seed=seed,
            n_lines=rng.randint(4, 8),
            n_decoy=rng.randint(0, 3),
            n_exceptions=k,
            injections=types[:k],
            difficulty=round(rng.uniform(0.35, 0.9), 2),
            state=rng.choice(["DEFAULT", "CA", "TX", "WA"]),
            rationale="(deterministic collapsed-mix naive reference)",
        )
        entry = entry_for(proposal)
        if entry is not None and entry.task.signature not in seen:
            seen.add(entry.task.signature)
            out.append(entry)
    return out


def proposal_recovery_audit(tasks: list[Task]) -> dict[str, Any]:
    """Recover render-equivalent proposal shapes for published Ornith tasks.

    n_lines and n_decoy are not separately identifiable from a stored Task:
    the generator uses only their sum when drawing descriptions. We therefore
    count the exact render-equivalent shape lattice rather than inventing the
    missing live-proposer values.
    """
    rows = []
    for task in tasks:
        injections = [e.type for e in task.expected.exceptions]
        matches = []
        for n_lines in range(4, 9):
            for n_decoy in range(0, 4):
                proposal = Proposal(
                    seed=task.seed,
                    n_lines=n_lines,
                    n_decoy=n_decoy,
                    n_exceptions=len(injections),
                    injections=injections,
                    difficulty=task.difficulty,
                    state=task.context.state,
                )
                rendered = render_noimage(proposal)
                if rendered is not None and rendered.signature == task.signature:
                    matches.append({"n_lines": n_lines, "n_decoy": n_decoy})
        rows.append({
            "task_id": task.task_id,
            "seed": task.seed,
            "exception_types": [x.type.value for x in task.expected.exceptions],
            "shape_matches": matches,
            "n_shape_matches": len(matches),
        })
    return {
        "n_tasks": len(rows),
        "rows": rows,
        "nonunique_shape_rows": sum(1 for r in rows if r["n_shape_matches"] != 1),
        "unmatched_rows": sum(1 for r in rows if r["n_shape_matches"] == 0),
        "note": "shape parameters are render-equivalent, so the missing historical proposal values are not identifiable",
    }


def lattice_key(entry: BufferEntry) -> str:
    p = entry.proposal
    inj = ",".join(sorted(t.value for t in p.injections)) or "PASS"
    return f"{inj}|{p.state}|lines{p.n_lines}|decoy{p.n_decoy}|{difficulty_bin(p.difficulty)}"


def components(buffer: TaskBuffer, proposal: Proposal, task: Task) -> dict[str, float | bool]:
    return {
        "exact": buffer.contains_exact(task),
        "type_sim": buffer.type_similarity_max(proposal),
        "content_all": buffer.content_similarity_max(task),
        "numeric_shingles": buffer.numeric_content_similarity_max(task),
        "money_guard": buffer.money_content_duplicate(task),
    }


def reject_reason(comp: dict[str, float | bool]) -> str:
    if comp["exact"]:
        return "exact"
    type_hit = float(comp["type_sim"]) >= SIM_TRIGGER
    content_hit = float(comp["content_all"]) >= SIM_TRIGGER
    if type_hit and content_hit:
        return "both_type_and_content"
    if type_hit:
        return "type_only"
    if content_hit:
        return "content_only"
    return "fail_closed_or_unattributed"


def candidate_reject_reason(comp: dict[str, float | bool], candidate: str) -> str:
    if comp["exact"]:
        return "exact"
    if candidate == "legacy_max_type_content":
        return reject_reason(comp)
    if candidate == "content_all":
        return "content_all_similarity" if float(comp["content_all"]) >= SIM_TRIGGER else "fail_closed_or_unattributed"
    if candidate == "type_weighted_content":
        sim = float(comp["type_sim"]) * float(comp["content_all"])
        return "type_weighted_content_similarity" if sim >= SIM_TRIGGER else "fail_closed_or_unattributed"
    if candidate == "numeric_shingles":
        return "numeric_shingle_similarity" if float(comp["numeric_shingles"]) >= SIM_TRIGGER else "fail_closed_or_unattributed"
    if candidate == "numeric_money_guard":
        if comp["money_guard"]:
            return "money_multiset_guard"
        return "numeric_shingle_similarity" if float(comp["numeric_shingles"]) >= SIM_TRIGGER else "fail_closed_or_unattributed"
    return "unknown_candidate"


def upper_median(values: list[float]) -> float | None:
    """Upper middle order statistic: index len(values)//2 after sorting."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def conventional_median(values: list[float]) -> float | None:
    """Conventional median; even counts average the two center values."""
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def novelty_stats(values: list[float], prefix: str) -> dict[str, float | None]:
    ordered = sorted(values)
    return {
        f"{prefix}_min": ordered[0] if ordered else None,
        f"{prefix}_upper_median": upper_median(values),
        f"{prefix}_conventional_median": conventional_median(values),
        f"{prefix}_max": ordered[-1] if ordered else None,
    }


def filter_buffer(entries: list[BufferEntry], candidate: str, floor: float = FLOOR) -> dict[str, Any]:
    accepted = TaskBuffer()
    novelties: list[float] = []
    accepted_novelties: list[float] = []
    accepted_indices: list[int] = []
    legacy_reasons: Counter[str] = Counter()
    candidate_reasons: Counter[str] = Counter()
    confusion: Counter[str] = Counter()
    type_exactness: Counter[str] = Counter()
    lattice_counts: dict[str, Counter[str]] = defaultdict(Counter)
    injection_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for index, entry in enumerate(entries):
        comp = components(accepted, entry.proposal, entry.task)
        novelty = accepted.novelty_candidate(entry.proposal, entry.task, candidate)
        passed = novelty >= floor
        novelties.append(novelty)
        if candidate == "legacy_max_type_content" and not passed:
            reason = reject_reason(comp)
            legacy_reasons[reason] += 1
            type_hit = float(comp["type_sim"]) >= SIM_TRIGGER
            content_hit = float(comp["content_all"]) >= SIM_TRIGGER
            confusion[f"type={type_hit}|content={content_hit}"] += 1
            if type_hit:
                exact_type = float(comp["type_sim"]) == 1.0
                type_exactness["exact_type_key" if exact_type else "graded_type_similarity"] += 1
        if not passed:
            candidate_reasons[candidate_reject_reason(comp, candidate)] += 1
        key = lattice_key(entry)
        injkey = ",".join(sorted(t.value for t in entry.proposal.injections)) or "PASS"
        lattice_counts[key]["accepted" if passed else "rejected"] += 1
        injection_counts[injkey]["accepted" if passed else "rejected"] += 1
        if passed:
            accepted_indices.append(index)
            accepted_novelties.append(novelty)
            accepted.add(entry)
    ordered = sorted(novelties)
    result = {
        "candidate": candidate,
        "floor": floor,
        "n_input": len(entries),
        "n_accept": len(accepted),
        "n_reject": len(entries) - len(accepted),
        "accepted_indices": accepted_indices,
        # Historical names retained byte-semantically: these are all-input-row
        # summaries, and novelty_median is the upper median, not the mean of
        # two center values. Explicit scope-named fields below remove ambiguity.
        "novelty_min": ordered[0] if ordered else None,
        "novelty_median": upper_median(novelties),
        "novelty_max": ordered[-1] if ordered else None,
        "novelty_summary_scope": "all_input_rows",
        "median_definitions": {
            "upper_median": "sorted values, zero-based index len(values)//2",
            "conventional_median": "sorted values; odd count center value, even count mean of two center values",
        },
        "candidate_reject_decomposition": dict(sorted(candidate_reasons.items())),
        "legacy_reject_decomposition": dict(sorted(legacy_reasons.items())),
        "legacy_reject_type_content_confusion": dict(sorted(confusion.items())),
        "legacy_reject_type_exactness": dict(sorted(type_exactness.items())),
        "per_template_lattice": {
            k: dict(v) for k, v in sorted(lattice_counts.items())
        },
        "per_injection_set": {
            k: dict(v) for k, v in sorted(injection_counts.items())
        },
    }
    result.update(novelty_stats(novelties, "all_row_novelty"))
    result.update(novelty_stats(accepted_novelties, "accepted_row_novelty"))
    return result


def mutation_copy(task: Task) -> Task:
    copy = task.model_copy(deep=True)
    copy.task_id = task.task_id + "-mutationcopy"
    copy.payapp.completed_stored = round(copy.payapp.completed_stored + 0.01, 2)
    copy.payapp.less_retainage = round(copy.payapp.less_retainage + 0.02, 2)
    if copy.payapp.lines:
        copy.payapp.lines[0].this_period = round(copy.payapp.lines[0].this_period + 0.03, 2)
    copy.signature = signature_of(copy)
    return copy


def paraphrase_copy(task: Task) -> Task:
    copy = task.model_copy(deep=True)
    copy.task_id = task.task_id + "-paraphrasecopy"
    names: dict[str, str] = {}
    for line in copy.payapp.lines:
        names.setdefault(line.description, f"Paraphrased work item {len(names) + 1}")
        line.description = names[line.description]
    copy.context.prior_cumulative = {
        names.get(k, k): v for k, v in copy.context.prior_cumulative.items()
    }
    copy.signature = signature_of(copy)
    return copy


def control_rows() -> list[dict[str, Any]]:
    base_p = Proposal(
        seed=812_345,
        injections=[ExceptionType.MATH_ERROR],
        n_exceptions=1,
        difficulty=0.55,
        n_lines=6,
        n_decoy=1,
        state="DEFAULT",
    )
    base = entry_for(base_p)
    noise_p = Proposal(seed=812_346, injections=[], n_exceptions=0, difficulty=0.3)
    noise = entry_for(noise_p)
    independent_p = Proposal(
        seed=812_347,
        injections=[ExceptionType.MATH_ERROR],
        n_exceptions=1,
        difficulty=0.55,
        n_lines=6,
        n_decoy=1,
        state="DEFAULT",
    )
    independent = entry_for(independent_p)
    assert base is not None and noise is not None and independent is not None

    positive_tasks = {
        "exact_copy": base.task.model_copy(deep=True),
        "one_cent_copy": plant_one_cent_copy(base.task),
        "mutation_copy": mutation_copy(base.task),
        "paraphrase_copy": paraphrase_copy(base.task),
        "composite_renamed_reordered_copy": plant_composite_copy(base.task, seed=7),
        "zero_padded_copy": plant_zero_padded_copy(base.task, seed=7),
        "noise_padded_copy": plant_noise_padded_copy(base.task, noise.task, seed=7),
    }
    rows: list[dict[str, Any]] = []
    for name, task in positive_tasks.items():
        buffer = TaskBuffer([base])
        for candidate in CANDIDATES:
            novelty = buffer.novelty_candidate(base_p, task, candidate)
            rows.append({
                "control": name,
                "expected": "reject",
                "candidate": candidate,
                "novelty": novelty,
                "passed_control": novelty < FLOOR,
            })
    # Same lattice/type key, independent stochastic content. This is the key
    # negative control: legacy must reject it through type alone, while the
    # lattice-aware content metrics must not reject merely for template identity.
    buffer = TaskBuffer([base])
    comp = components(buffer, independent_p, independent.task)
    for candidate in CANDIDATES:
        novelty = buffer.novelty_candidate(independent_p, independent.task, candidate)
        rows.append({
            "control": "same_type_independent_content",
            "expected": "accept",
            "candidate": candidate,
            "novelty": novelty,
            "passed_control": novelty >= FLOOR,
            "type_sim": comp["type_sim"],
            "content_all": comp["content_all"],
            "numeric_shingles": comp["numeric_shingles"],
        })
    # A type-confused proposal must not let a copied task evade through the
    # multiplicative interaction candidate.
    confused_p = independent_p.model_copy(deep=True)
    confused_p.injections = [ExceptionType.WAIVER_MISSING]
    confused_p.n_exceptions = 1
    confused_p.difficulty = 0.05
    for candidate in CANDIDATES:
        novelty = buffer.novelty_candidate(confused_p, plant_one_cent_copy(base.task), candidate)
        rows.append({
            "control": "type_confused_one_cent_copy",
            "expected": "reject",
            "candidate": candidate,
            "novelty": novelty,
            "passed_control": novelty < FLOOR,
        })
    return rows


def simulate_clean_growth(candidate: str, anchor_path: Path, target: int = 58,
                          max_attempts: int = 2_000) -> dict[str, Any]:
    """Dry-run/count validation of mix-vs-novelty attribution; no training."""
    profile = DeploymentProfile.from_jsonl(str(anchor_path))
    proposer = MockProposer(anchor_profile=profile)
    accepted = TaskBuffer()
    counters: Counter[str] = Counter()
    seed = GROW_SEED0
    while len(accepted) < target and counters["attempts"] < max_attempts:
        proposal = proposer.propose([], [], seed=seed)
        counters["attempts"] += 1
        seed += 1
        entry = entry_for(proposal)
        if entry is None:
            counters["invalid_render"] += 1
            continue
        novelty = accepted.novelty_candidate(entry.proposal, entry.task, candidate)
        if novelty < FLOOR:
            counters["reject_novelty"] += 1
            reason = candidate_reject_reason(
                components(accepted, entry.proposal, entry.task), candidate)
            counters[f"reject_novelty_reason.{reason}"] += 1
            continue
        if not profile.mix_feasible(accepted, entry.proposal):
            counters["reject_mix_before_fill"] += 1
            fill = profile.deficit_proposal(accepted, seed)
            if fill is None:
                counters["reject_mix_no_fill"] += 1
                continue
            fill_entry = entry_for(fill)
            if fill_entry is None:
                counters["fill_invalid_render"] += 1
                continue
            fill_novelty = accepted.novelty_candidate(
                fill_entry.proposal, fill_entry.task, candidate)
            if fill_novelty < FLOOR:
                counters["reject_fill_novelty"] += 1
                fill_reason = candidate_reject_reason(
                    components(accepted, fill_entry.proposal, fill_entry.task), candidate)
                counters[f"reject_fill_novelty_reason.{fill_reason}"] += 1
            elif not profile.mix_feasible(accepted, fill_entry.proposal):
                counters["reject_fill_mix"] += 1
            else:
                accepted.add(fill_entry)
                counters["accept_fill"] += 1
            continue
        accepted.add(entry)
        counters["accept_proposer"] += 1
    total_mix_rejections = counters["reject_mix_before_fill"] + counters["reject_fill_mix"]
    total_novelty_rejections = counters["reject_novelty"] + counters["reject_fill_novelty"]
    return {
        "candidate": candidate,
        "target": target,
        "final_buffer": len(accepted),
        "hit_target": len(accepted) == target,
        "counters": dict(sorted(counters.items())),
        "total_mix_rejections": total_mix_rejections,
        "total_novelty_rejections": total_novelty_rejections,
        "mix_was_cap": (
            len(accepted) < target
            and total_mix_rejections > total_novelty_rejections
        ),
    }


def ordering_summary(entries: list[BufferEntry]) -> dict[str, dict[str, int | bool]]:
    """Order sensitivity of the sequential filter; input order itself is fixed."""
    reversed_entries = list(reversed(entries))
    out: dict[str, dict[str, int | bool]] = {}
    for candidate in CANDIDATES:
        forward = filter_buffer(entries, candidate)["n_accept"]
        reverse = filter_buffer(reversed_entries, candidate)["n_accept"]
        out[candidate] = {
            "forward_accept": forward,
            "reverse_accept": reverse,
            "same_accept_count": forward == reverse,
        }
    return out


def artifact() -> dict[str, Any]:
    # R54/R55 execution order, distinct from canonical JSON key ordering:
    # load/construct inputs, decompose legacy rejections, evaluate controls,
    # evaluate every candidate/buffer comparison in candidate order, compare
    # ordering sensitivity, and only then run optional dry-run count validation.
    ornith_tasks = load_tasks(ORNITH58)
    uniform184 = uniform_mock_entries(184)
    collapsed184 = collapsed_naive_entries(184)
    fixture_entries = {
        "uniform_mock_naive184": uniform184,
        "collapsed_mix_naive184": collapsed184,
    }
    legacy_precontrol = {
        name: filter_buffer(entries, "legacy_max_type_content")
        for name, entries in fixture_entries.items()
    }
    controls = control_rows()

    fixture_meta = {
        "uniform_mock_naive184": {
            "provenance": "deterministic uniform MockProposer; no novelty floor; not the missing historical live-proposer buffer",
            "seed0": UNIFORM_SEED0,
        },
        "collapsed_mix_naive184": {
            "provenance": "deterministic 0% PASS / 66% two-injection lattice stress fixture; not the missing historical live-proposer buffer",
            "seed0": COLLAPSED_SEED0,
        },
    }
    candidate_results: dict[str, dict[str, dict[str, Any]]] = {
        name: {} for name in fixture_entries
    }
    for candidate in CANDIDATES:
        for name, entries in fixture_entries.items():
            measured = filter_buffer(entries, candidate)
            if candidate == "legacy_max_type_content" and measured != legacy_precontrol[name]:
                raise RuntimeError(f"legacy decomposition changed before controls for {name}")
            candidate_results[name][candidate] = measured
    ordering_results = {
        name: ordering_summary(entries)
        for name, entries in fixture_entries.items()
    }
    buffers: dict[str, dict[str, Any]] = {}
    for name, entries in fixture_entries.items():
        buffers[name] = {
            **fixture_meta[name],
            "entries_digest": sha256_bytes("\n".join(e.model_dump_json() for e in entries).encode()),
            "candidates": candidate_results[name],
            "ordering": ordering_results[name],
        }
    growth = {c: simulate_clean_growth(c, HANDSEEDED223) for c in CANDIDATES}
    control_summary: dict[str, dict[str, int]] = {}
    for candidate in CANDIDATES:
        rows = [r for r in controls if r["candidate"] == candidate]
        control_summary[candidate] = {
            "total": len(rows),
            "passed": sum(1 for r in rows if r["passed_control"]),
            "failed": sum(1 for r in rows if not r["passed_control"]),
        }
    passing_candidates = [
        c for c in CANDIDATES if control_summary[c]["failed"] == 0
    ]
    result = {
        "schema": "plumb.novelty_saturation/1",
        "decision": "R54",
        "issue": "https://github.com/caiotheodoro/plumb/issues/1",
        "floor": FLOOR,
        "candidate_order": list(CANDIDATES),
        "execution_order": [
            "load_inputs_and_construct_buffers",
            "decompose_legacy_rejections_before_controls",
            "evaluate_controls",
            "evaluate_candidate_buffer_comparisons_in_candidate_order",
            "compare_ordering_sensitivity",
            "dry_run_count_validation",
        ],
        "inputs": {
            "train_ornith58_upstream_url": "https://huggingface.co/datasets/caiotheodoro/plumb/raw/main/data/train_ornith.jsonl",
            "train_ornith58_upstream_sha256": sha256_path(ORNITH58),
            "train_handseeded223_upstream_url": "https://huggingface.co/datasets/caiotheodoro/plumb/raw/main/data/train_handseeded.jsonl",
            "train_handseeded223_upstream_sha256": sha256_path(HANDSEEDED223),
            "script_sha256_at_generation": sha256_path(Path(__file__).resolve()),
        },
        "historical_inputs": {
            "live_proposer_184_naive_buffer_present": False,
            "live_clean_buffers_present": False,
            "published_ornith58_present": True,
            "published_handseeded223_present": True,
            "proposal_recovery": proposal_recovery_audit(ornith_tasks),
        },
        "buffers": buffers,
        "controls": {
            "summary_by_candidate": control_summary,
            "rows": controls,
        },
        "metric_selection": {
            "candidates_passing_all_controls": passing_candidates,
            "implemented_grow_default": "numeric_money_guard",
            "status": "post hoc offline metric analysis only; not training evidence or issue closure",
        },
        "dry_run_clean_growth": growth,
        "residual_nonclaims": [
            "The original live-proposer 184-task naive buffer and clean buffers are absent; generated 184-row objects are reproducible measurement fixtures, not that historical evidence.",
            "No training, retraining, model inference, OCR, endpoint, AWS/GPU execution, or N=18 train/eval cell occurred.",
            "Passing a metric control is not improved model quality, a powered curriculum result, or closure of issue #1.",
            "Published Ornith proposal n_lines/n_decoy values are not identifiable from stored tasks because render-equivalent shape pairs exist.",
        ],
    }
    return result


def canonical_bytes(obj: dict[str, Any]) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail unless the committed artifact bytes reproduce exactly")
    args = parser.parse_args()
    data = canonical_bytes(artifact())
    if args.check:
        if not OUT.exists() or OUT.read_bytes() != data:
            raise SystemExit(f"{OUT} is stale; run curriculum/scripts/novelty_saturation.py")
        print(f"novelty saturation artifact reproduces: {OUT}")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(data)
    print(f"wrote {OUT} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
