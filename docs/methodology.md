# Plumb — Methodology (shared across the four forge repos)

**plumb-specific divergence note:** this file began as shared method text. For plumb, training runs on AWS only (`g5.xlarge`, A10G 24 GB); stop the instance after use. Modal is backup only when that instance is unavailable. The copied cloud placeholder is retained only as a non-identifying provenance marker, not as a live compute path.

This is the recipe of ReconForge (a separate repository, 1.7B LoRA; its
results are not reproduced or checked in this repository), planned at 28B
multimodal Qwen scale. No Plumb model has been compared with a frontier
model on the full benchmark; see the README status block.

## 1. Seeded synthetic data + verifier-as-oracle

- A seeded generator draws true facts, injects a **known** violation set,
  and derives "as printed" fields that realize exactly that set.
- A **deterministic oracle** recomputes the violations from the printed
  fields — no model, no LLM judge.
- A **self-check gate** runs every candidate task through the oracle and
  regenerates on disagreement, so oracle agreement is a property.
- Same seed → same tasks (byte-identical signatures).

## 2. Contamination control

- Task signature = SHA-256 over sorted ground-truth fields.
- Train/val/benchmark are signature-disjoint; a leak probe must fire 1.0 on
  intentional leaks and 0.0 on clean sets (ROC).

## 3. Training (SOTA 2026)

1. **SFT cold-start**: QLoRA 4-bit on verifier-filtered traces distilled from
   a stronger model. RLVR data never mixed in.
2. **RLVR**: GRPO with the Dr. GRPO fix (drop per-token length normalization),
   DAPO-style decoupled clip (high 1.0 / low 0.2), dynamic sampling of
   non-saturated prompts, G≈8–16, outcome-verifier-as-oracle only (no PRM —
   narrow, machine-verifiable output; safest against reward hacking).
3. **Self-play**: ReST-EM / expert iteration rounds + one s1-style curation
   pass (~1k high-difficulty traces).
4. **Judges**: pairwise, position-swapped, temp 0, majority of 3, bootstrap
   CIs, kappa ≥ 0.85 vs a golden-100 set. Only for residual prose.

## 4. Evaluation

- Core metrics are deterministic (oracle-scored). Head-to-head vs frontier
  (Qwen3.8-2.4T-A95B, DeepSeek v4-flash) and vs the base model zero-shot, on
  identical inputs and scoring code.
- Frontier eval runs concurrent with JSONL checkpointing (resumable).

## 5. Compute

Training runs on AWS (`g5.xlarge`, A10G 24 GB; see `docs/HANDOFF.md`). Stop the instance after use. Modal is backup only when that instance is unavailable. The copied placeholder `your-gcp-project` (`you@example.com`) is historical provenance, not a live GCP fallback.

## 6. Honest reporting

Every repo records negative results in `docs/DECISIONS.md` with evidence.
Base-model and eval numbers are self-measured on self-built benchmarks; that
is the point — the methodology is published with the numbers.