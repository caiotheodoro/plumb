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

## Status (2026-08-19)

- **P0 scaffold**: complete — README, CONTRACTS, forge (schema, recompute
  oracle, generator, score, contamination, cli), model, cloud, docs.
- **P1 forge**: complete — difficulty now real (near-miss, decoys, OCR/
  hand-stamp augmentation), state retainage rule registry, extended scorer
  (precision, HIGH recall, corrected-figure exact match), first-class
  benchmark partition, DOUBLE_COUNT fix. 21 forge tests green.
- **P1 model**: complete — dataset builder (sha256 self-checked re-render),
  train_config, config loader, benchmark_eval with normalization bridge +
  JSONL checkpoint/resume, hardened parse(), and the **`plumb_model.train`
  entry point** (the module Dockerfile/gcp invoke) with a smoke path. 55 model
  tests green.
- **P1 cloud**: complete — modal_train fixes (4-bit, real dataset via the
  shared train path, multimodal processor, local_entrypoint, smoke path), lean
  Dockerfile, gcp_spot guard, modal_rlvr skeleton with a working reward()
  bridge. 7 eval tests green.
- **Verified green**: `make validate` (83 tests across forge/model/eval);
  1000-task benchmark (770 FLAG) train_overlap=0; leak-probe ROC clean;
  oracle ceiling 1.0000 on all metrics via `make eval` + `make bench`.
- **P3 DeltaNet smoke gate: PASSED on A100 40GB** (2026-08-19). L4 24GB OOMs
  on the 28B VL model (see DECISIONS.md); `PLUMB_GPU=A100` is now the default.
  4 steps, loss 8.11→5.43, token acc 0.40→0.52, adapter saved to
  `plumb-checkpoints/sft/final` + reload round-trip. Frontier baselines live:
  DeepSeek 1000-task (recall 0.458, HIGH 0.480, precision 0.132), gpt-4o
  100-task reference.
- **Remaining:** P4 RLVR (trainer body in `cloud/modal_rlvr.py`), full gpt-4o
  1000-task run, Qwen frontier row (needs a reachable Qwen endpoint), then
  P6 writeup.

## Next actions

1. **P4**: implement the `cloud/modal_rlvr.py` GRPO/Dr.GRPO trainer body
   (reward() bridge is already wired against the forge oracle) and run SFT +
   RLVR on A100 (`modal run cloud/modal_train.py --epochs 3` then
   `modal run cloud/modal_rlvr.py`).
2. Run the full 1000-task gpt-4o benchmark (concurrency 1, ~4h, resumable) to
   replace the 100-task reference.
3. Wire a reachable Qwen endpoint (`QWEN_BASE_URL`/`QWEN_API_KEY`) to populate
   the Qwen frontier row, or record it as unreachable with the keys available.
4. P5+ judge calibration (CONTRACTS §7) vs a golden-100 subset (spec in
   `eval/README.md`), then P6 head-to-head + BENCHMARK.md writeup.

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
