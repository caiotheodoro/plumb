# Payforge — Handoff

## Status (2026-08-17)
- **P0 scaffold**: README, CONTRACTS, forge (schema, recompute oracle,
  generator, score, contamination, cli — 5 tests green, pilot/split/leakprobe
  green), model, cloud, docs.
- **P1 pending**: state retainage/prompt-pay rule registry; OCR-noise and
  hand-stamp augmentation; near-miss difficulty (off-by-one cents).
- **P2+ pending**: golden benchmark (seed 777), dataset builder, SFT, RLVR,
  head-to-head.

## Next actions
1. P1 rule registry + augmentation.
2. Smoke LoRA on Modal (DeltaNet tooling gate).

## Environment
- Modal profile `your-modal-profile`; gcloud you@example.com /
  your-gcp-project (Compute API on, GPU quota 1000).
- `make sync` then `make validate`.
