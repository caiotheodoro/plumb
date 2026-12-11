"""Command-line interface for the split PLUMB-V06-SCAN harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from plumb_forge.v06_score import stability_audit_rows
from plumb_forge.v06_spec import AUDIT_N_PER_SEED, DESIGN_QUADRUPLES

from .v06_pipeline_audit import leak, validate
from .v06_pipeline_comparator import comparator, train_constant
from .v06_pipeline_core import ART, base_artifact, freeze, read_jsonl, write_json
from .v06_pipeline_frame import frame_comparator
from .v06_pipeline_generate import generate_audit, generate_one, write_seed_frame
from .v06_pipeline_model import prepare_model_frame, score_model
from .v06_pipeline_verdict import terminal_verdict


def dry_run(outdir: Path, n: int) -> dict:
    """Mock-scale validation of every non-model harness stage on design seeds."""
    outdir.mkdir(parents=True, exist_ok=True)
    results = {}
    for quad in DESIGN_QUADRUPLES:
        q, taskdicts, metas, cpu = generate_one((quad, n, "design", True))
        write_seed_frame(outdir, q, taskdicts, metas)
    results["oracle"] = validate(outdir, legibility_sample=0)
    results["leak_smoke"] = leak(outdir, exact=False)
    results["comparator"] = comparator(outdir, n=max(2, min(4, n)), seeds=None)
    results["train_constant_smoke"] = train_constant(outdir, n=max(10, n))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--out", type=Path, default=ART / "freeze.json")
    p = sub.add_parser("generate-audit")
    p.add_argument("--n", type=int, default=AUDIT_N_PER_SEED)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--no-legibility", action="store_true")
    p.add_argument("--outdir", type=Path, default=ART)
    p = sub.add_parser("validate")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--legibility-sample", type=int, default=0)
    p = sub.add_parser("leak")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--no-exact", action="store_true")
    p = sub.add_parser("comparator")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p = sub.add_parser("train-constant")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--n", type=int, default=1000)
    p = sub.add_parser("prepare-model")
    p.add_argument("--outdir", type=Path, default=ART)
    p = sub.add_parser("frame-comparator")
    p.add_argument("--outdir", type=Path, default=ART)
    p = sub.add_parser("terminal-verdict")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--resource-infeasible", action="store_true")
    p.add_argument("--incomplete", action="store_true")
    p.add_argument("--output-name", default="verdict.json")
    p = sub.add_parser("stability")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--primary-run", type=Path, required=True)
    p.add_argument("--repeat-run", type=Path, required=True)
    p = sub.add_parser("score-model")
    p.add_argument("--outdir", type=Path, default=ART)
    p.add_argument("--run-file", type=Path, required=True)
    p = sub.add_parser("dry-run")
    p.add_argument("--outdir", type=Path, default=ART / "dry-run")
    p.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    if args.cmd == "freeze":
        obj = freeze(args.out)
        print(json.dumps({"wrote": str(args.out), "schema": obj["schema"], "paper_feasible": obj["paper_token_budget"]["paper_feasible"]}, indent=2))
    elif args.cmd == "generate-audit":
        generate_audit(args.n, args.procs, not args.no_legibility, args.outdir)
        print(json.dumps({"wrote": str(args.outdir), "n_per_seed": args.n}))
    elif args.cmd == "validate":
        obj = validate(args.outdir, args.legibility_sample)
        print(json.dumps({"gate_pass": obj["gate_pass"], "disagreements": obj["disagreement_count"], "mutations": obj["mutation_summary"]}, indent=2))
    elif args.cmd == "leak":
        obj = leak(args.outdir, exact=not args.no_exact)
        print(json.dumps({"verdict": obj["verdict"], "wrote": str(args.outdir / "leak_audit.json")}, indent=2))
    elif args.cmd == "comparator":
        obj = comparator(args.outdir, args.n, args.seeds)
        print(json.dumps({"summary": obj["summary"], "ceiling": obj["programmatic_ceiling"]}, indent=2))
    elif args.cmd == "train-constant":
        obj = train_constant(args.outdir, args.n)
        print(json.dumps({"ids": obj["selection"]["ids"], "train_verdict_accuracy": obj["selection"]["train_verdict_accuracy"]}, indent=2))
    elif args.cmd == "prepare-model":
        obj = prepare_model_frame(args.outdir)
        print(json.dumps({"n": obj["n"], "frame_sha256": obj["frame_sha256"]}, indent=2))
    elif args.cmd == "frame-comparator":
        obj = frame_comparator(args.outdir)
        print(json.dumps({"ceiling": obj["programmatic_ceiling"], "template": obj["template_ocr_decimal"]}, indent=2))
    elif args.cmd == "terminal-verdict":
        obj = terminal_verdict(args.outdir, args.resource_infeasible, args.incomplete, args.output_name)
        print(json.dumps({"verdict": obj["verdict"], "terminal_outcome": obj["terminal_outcome"], "output": args.output_name}, indent=2))
    elif args.cmd == "stability":
        obj = stability_audit_rows(list(read_jsonl(args.primary_run)), list(read_jsonl(args.repeat_run)), 40)
        obj.update(base_artifact("plumb.v06_stability/1"))
        write_json(args.outdir / "stability_audit.json", obj)
        print(json.dumps({"answered_pairs": obj["answered_pairs"], "raw_disagreements": obj["raw_disagreements"], "underpowered": obj["underpowered"]}, indent=2))
    elif args.cmd == "score-model":
        obj = score_model(args.outdir, args.run_file)
        print(json.dumps({"verdict": obj["verdict"], "model_summary": obj["model_summary"]}, indent=2))
    elif args.cmd == "dry-run":
        dry_run(args.outdir, args.n)
        print(json.dumps({"dry_run": "complete", "outdir": str(args.outdir)}, indent=2))



if __name__ == "__main__":
    main()
