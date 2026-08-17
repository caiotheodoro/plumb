# Plumb — Handoff (fresh-agent bootstrap)

**What this is:** a fine-tune of Qwen3.8-27B (28B multimodal, Apache-2.0) that
reviews AIA G702/G703 pay applications → PASS or line-level exceptions with
corrected figures (construction payment QC). Specs: `README.md` (atomic
spec), `CONTRACTS.md` (fixed benchmark contracts), `docs/methodology.md`
(shared recipe across specula, suture, plumb, habeas).

## Repo map

```
forge/    plumb_forge: seeded pay-app generator + recompute verifier-as-oracle
          + contamination monitor + CLI (pilot/split/leakprobe)
model/    plumb_model: dataset builder (stub), benchmark eval (stub),
          schema.py = model-output contract + parser + SYSTEM_PROMPT
cloud/    Modal app (L4 24GB, QLoRA) + Dockerfile + GCP spot script
eval/     deterministic golden harness notes
docs/     DECISIONS.md, BENCHMARK.md (report template), HANDOFF.md,
          methodology.md
```

## Status (2026-08-17)

- **P0 scaffold**: complete — README, CONTRACTS, forge (schema, recompute
  oracle, generator, score, contamination, cli), model, cloud, docs.
- **Verified green**: `make validate` (5 tests; every exception type
  reachable); 400-task pilot (299 FLAG), split overlap 0, contamination
  leak-probe ROC clean.
- **P1+ not started**: rule registry, golden benchmark, dataset builder, SFT,
  RLVR, head-to-head.

## Next actions

1. **P1**: state retainage/prompt-pay rule registry; OCR-noise + hand-stamp
   augmentation; near-miss difficulty (off-by-one cents, borderline %).
2. **P2**: build golden benchmark (seed 777) via the CLI.
3. **P3**: dataset builder + **smoke LoRA on Modal** to validate Qwen3.8-27B
   DeltaNet fine-tuning tooling (shared gate; specula is the lead).
4. Wire a provider adapter into `benchmark_eval._predict_one` for head-to-head.

## Bootstrap (fresh agent)

```sh
cd ~/Documents/personal/plumb
make sync && make validate
cd forge && uv run python -m plumb_forge.cli pilot --seed 7 --n 400 --out data/pilot.jsonl
cd forge && uv run python -m plumb_forge.cli split --pilot data/pilot.jsonl --out-train data/train.jsonl --out-val data/val.jsonl
cd forge && uv run python -m plumb_forge.cli leakprobe --train data/train.jsonl --eval-file data/val.jsonl
```

## Environment (already configured)

- **Modal**: profile `your-modal-profile` (token verified 2026-08-17, $30/mo free
  credit, L4 24GB). Volume `plumb-checkpoints`.
- **gcloud**: active account `you@example.com`, project
  `your-gcp-project`, Compute API enabled, GPU quota 1000 (spot L4
  fallback).
- uv + Python ≥3.11; macOS: `make sync` runs `chflags -R nohidden .venv`.

## Parallel repos

specula (food-label compliance — lead), suture (policy-issuance QC), habeas
(I-9 validation). Same scaffold/methodology; independently operable.
