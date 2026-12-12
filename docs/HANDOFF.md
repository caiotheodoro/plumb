> **Historical: status as of 2026-08-23.** Current state: README Status, `docs/PLAN-STATUS.md`, `docs/CLAIMS.json`; current operational cloud rules: `AGENTS.md`, `docs/methodology.md` §5, and `cloud/README.md`. Nothing below is a current cloud-operability, instance, path, or smoke-test claim; re-verify any historical AWS note before use.

# Plumb — Handoff (fresh-agent bootstrap)

**What this is:** an extract-then-verify pay-app QC loop. A 7B VLM
(`Qwen/Qwen2.5-VL-7B-Instruct`) transcribes printed AIA G702/G703 fields;
`plumb_forge.verify.verify(payapp, context)` merges that extraction with
ground-truth `ContractContext` and emits PASS/FLAG + line-level exceptions.
Specs: `README.md` (atomic spec), `CONTRACTS.md` (fixed benchmark contracts),
`docs/methodology.md` (shared recipe across specula, suture, plumb, habeas).

```
image → Qwen2.5-VL-7B extractor → PayApplication JSON
                                    + gt ContractContext
                                    → verify() → verdict → score_predictions
```

Model metric = **field accuracy** (0.005 tolerance). Product metric =
end-to-end oracle scores. `CO_EXCEEDED` and `WAIVER_MISSING` are
**context-side** — they fire from `ctx` even with a perfect extraction.

## Repo map

```
forge/       plumb_forge: seeded pay-app generator + recompute verifier-as-oracle
             + contamination monitor + CLI (pilot/split/leakprobe)
model/       plumb_model: extract.py, dataset_builder (target extract|verdict),
             train.py (7B bf16 LoRA), benchmark_eval --mode extract
curriculum/  Path A (1.7B text proposer) — locked, see PATH_A_RESULTS.json
cloud/       Modal L4 backup (7B fits); 28B path is dead
eval/        deterministic golden harness notes
docs/        DECISIONS.md, BENCHMARK.md, HANDOFF.md, methodology.md,
             PATH_A_RESULTS.json, ROUND2_RESULTS.json
```

## Status (2026-08-23)

- **P0–P1 scaffold**: complete. Oracle ceiling 1.0000. 21 forge + 7 eval tests.
- **Path A curriculum** (1.7B text): done. Blend has the best point
  estimates; paired, only precision and exact match separate from
  hand-seeded, and no arm separates above always-FLAG on verdict accuracy
  (`docs/PATH_A_PAIRED.json`). Ornith-only loses.
  Locked in `docs/PATH_A_RESULTS.json`. Hub:
  [dataset](https://huggingface.co/datasets/caiotheodoro/plumb) ·
  [handseeded](https://huggingface.co/caiotheodoro/plumb-handseeded) ·
  [ornith](https://huggingface.co/caiotheodoro/plumb-ornith) ·
  [blended](https://huggingface.co/caiotheodoro/plumb-blended) ·
  [collection](https://huggingface.co/collections/caiotheodoro/plumb-6a89f2ea18c97d11b0238529).
  Notion draft: https://app.notion.com/p/Ornith-1-5-Wrote-Its-Own-Training-Data-Distribution-Match-Won-3c3edebd9fcf8161a60acd6435c17bed
  Issues: github.com/caiotheodoro/plumb #1–#5.
- **Round 1 (28B verdict SFT)**: closed. Format fixed (parse 1.0), precision
  0.90, severity-weighted recall 0.146. The 28B PASSes FLAG docs because many types
  are not on the image. Do not resume 28B train/eval/AWQ.
- **Round 2 extract-then-verify: landed.** All rounds tracked in
  `docs/ROUND2_RESULTS.json` (rounds 2a-2g + Round 1, with a `known_gaps`
  block). Read that file, not this summary, for the numbers.
  - Harness in-repo: `model/src/plumb_model/extract.py` +
    `model/tests/test_extract.py`. Perfect extraction scores 1.0. Shared
    `IMAGE_MAX_SIDE=768` (Round 0's 256px eval resize is gone).
  - Default `BASE_MODEL=Qwen/Qwen2.5-VL-7B-Instruct`. Train
    `--target extract` (default), `AutoModelForImageTextToText`, bf16 LoRA
    (no bitsandbytes), `max_length` 2048.
  - 103 tests green: 75 model / 21 forge / 7 eval (as of that date; the
    current count is whatever `make validate` prints).
  - A10G (`<instance-id>`, g5.xlarge): smoke OK (16 tasks, 4 steps,
    11.7s). 1-epoch SFT on `forge/data/train.jsonl` (223 tasks, 56 steps,
    378.8s, loss 0.3695). Adapter: `/home/ubuntu/sft-extract/final`.
  - 50-task extract eval (223 × 1 ep): parse 0.96, **field accuracy 0.256**,
    recall 0.748, precision 0.085. Numbers were wrong; recall was noise.
- **Round 2b (3881 × 1 ep): done.** field accuracy 0.322. Adapter:
  `/home/ubuntu/sft-extract-5k/final`.
- **Round 2c (3881 × 2 ep): done.** Continued via `train.py --adapter`.
  Loss 0.267 → 0.186. Adapter: `/home/ubuntu/sft-extract-5k-ep2/final`.
  Same 50 tasks: **field accuracy 0.374** (min 0.30, max 0.48, none
  above 0.50), parse 1.00, line-count 50/50, recall 0.892, precision
  0.122, 9.18 FP/task. Recall/precision flat vs 2b. A 3rd epoch will
  not fix digits at 512px.
- **Round 2d (3881 × 1 ep @768px): done.** Shared `IMAGE_MAX_SIDE=768`.
  From-scratch SFT, 971 steps, 2h39m, loss 0.154, 22.5 GB, no OOM.
  Adapter: `/home/ubuntu/sft-extract-768/final`. Same 50 tasks:
  **field accuracy 0.387** (max 0.50), recall 0.983, precision 0.131,
  8.90 FP/task. +1.3pp vs 512×2. Pixels are not the digit unlock.
- **Round 2e (3881 × 1 ep @ extract-view): done.** New
  `render_extract_view()` (large-type / G703-crop, separate from the
  sha256-checked official scan) used for SFT + eval. From-scratch SFT,
  971 steps, ~2h55m, loss 0.141, token acc 0.933, no traceback.
  Adapter: `/home/ubuntu/sft-extract-view/final`. Same 50 tasks:
  **field accuracy 0.404** (median 0.40, max **0.647** — first task
  ever above 0.50), recall 0.961, precision 0.140, 8.68 FP/task. +1.7pp
  macro vs 768px raw scan; ceiling moved more than the median. Only
  2/50 tasks cleared 0.50 — high per-task variance, not a systemic fix.
- **Round 2f — root cause found and fixed: done.** The 0.25–0.40
  ceiling across every round (2a–2e) was a rendering bug, not the
  model. `render_extract_view` (and the official `render_app`) printed
  money with Python's `:g` format — silently dropped cents on 85% of
  benchmark fields, scientific notation on 0.7%. The printed image
  never carried the answer the scorer required. Fixed to `:,.2f`
  (+ stopped truncating `description` to 20 chars, which broke another
  4.5% of lines). Retrained 3881×1ep from scratch on the fixed view.
  Same 50 tasks: **field accuracy 1.000 — NARROWED: clean extract view only,
  not the official scan/render path** — recall 1.000, precision
  1.000, 0 FP/task — every field on every task exact, spot-checked as
  genuine (not a degenerate/zero-field artifact). Adapter:
  `/home/ubuntu/sft-extract-view-fixed/final`. Full writeup in
  DECISIONS.md.
- **Round 2g (confirm at 300 tasks): done.** `sft-extract-view-fixed/final`
  re-eval'd (no retrain) against the first 300 benchmark tasks (superset
  of the 50 from 2f). **Field accuracy 1.000 on all 300 — NARROWED: clean
  extract view only, not the official scan/render path** — recall
  1.000, precision 1.000, 0 FP/task, 0 tasks below 1.0. Not a 50-task
  fluke. `/tmp/extract300-view-fixed.jsonl`.
- **Round 3 (official scan fixed): done.** `render_app` money now
  `:,.2f` via a single `_money()` helper; 86.0% of official-scan money
  fields were previously unrecoverable (27,607/32,112), now 0.
  Benchmark + pilot/train/val + pilot5k/train5k/val5k all regenerated
  and hash-gate clean, contamination 0. See DECISIONS 2026-08-23
  Round 3. **`make bench-gen` was silently generating from a stale
  cached wheel** (`UV_NO_EDITABLE=1`); `bench-gen`/`study` now depend
  on a `rebuild` target.
- **Not next:** P4 RLVR on the 28B. That sentence is retired.
- **Instrumentation (decisions R52/R53, 2026-12-12):** `field_accuracy`
  rows now carry a `misses` list — exactly which fields missed, with
  category (value/description mismatch, missing/extra line, summary miss,
  informational line-count mismatch), positional line index, and an
  occurrence-order copy ordinal for repeated descriptions. That ordinal is
  the positional/`field_prf` tiebreak convention, not physically stable
  identity; inserted or missing lines can cascade later positional
  comparisons, so read diagnostics beside `line_count_mismatch` and
  set-based `field_prf`. Individual diagnostic strings are clipped, but
  there is no global record/byte cap: record count scales linearly with
  compared line count so exact diagnostics are not dropped. Parsed
  nonfinite numeric values (`NaN`/`Infinity`/`-Infinity`) score as misses,
  remain nonfinite in diagnostics, and are rejected by strict JSON
  serialization. `summarize_extract` exposes separate exact units:
  `field_miss_events_total`/`field_miss_events_by_category` count
  non-informational diagnostic events, while
  `missed_scored_fields_total`/`missed_scored_fields_by_category`/
  `missed_scored_fields_by_field` count scored fields (six for a whole
  line); informational line-count records count only in
  `line_count_mismatches`. This is machinery for future extract-eval rows
  only: it changes no scoring number, no oracle verdict, and no historical
  artifact, and it is not a precision improvement. Rows written before
  this change have no `misses` key and are not rescored.

## Next actions

1. **Get Round 2's evidence off the A10G.** The adapter of record
   (`/home/ubuntu/sft-extract-view-fixed/final`) and every extract eval
   JSONL live only in `/tmp` on `<instance-id>`. Until they are
   copied off, the field-accuracy 1.000 result is an unreproducible claim.
   While there, recover `corrected_figure_exact_match` and `high_recall`
   from `/tmp/extract300-view-fixed.jsonl` and fill in the `null`s in
   `docs/ROUND2_RESULTS.json` — exact match is one of the five README
   target metrics and is currently unrecorded.
2. **`render_app`'s `:g` bug: FIXED (Round 3).** Benchmark and all
   seeded sets regenerated. The regen was content-preserving — every
   row differs in `image_payapp_sha256` and nothing else, so Path A,
   the oracle ceiling, and the text-mode frontier rows stay comparable.
   **Every image-scored result is now invalid**, including gpt-4o's
   0.146 (scored on the broken scan) and the Round-2 adapter, which
   was trained on the extract view and has never seen this render.
   Re-run the frontier gate, then the 7B, on the new scan.
3. Keep context-side classes (`CO_EXCEEDED`, `WAIVER_MISSING`) labeled.
4. Modal L4 is the backup if the A10G is down. 7B bf16 LoRA fits.
5. **All training runs on AWS** (`<instance-id>`), not locally,
   not defaulted to Modal — user instruction, 2026-08-23.

## Bootstrap (fresh agent)

```sh
cd ~/Documents/personal/plumb
make sync && make validate
cd model && uv run python -m pytest -q
# extract-target records (no GPU):
#   python -m plumb_model.dataset_builder --tasks-file forge/data/train.jsonl --target extract
# A10G train (existing box; start the instance first):
#   ssh -i ~/.ssh/plumb-diag2.pem ubuntu@<public-ip>
#   PYTHONPATH=/home/ubuntu/plumb/model/src:/home/ubuntu/plumb/forge/src \
#     /home/ubuntu/venv/bin/python -m plumb_model.train \
#     --data /home/ubuntu/plumb/forge/data/train.jsonl \
#     --target extract --epochs 1 --out /home/ubuntu/sft-extract-5k \
#     --adapter /home/ubuntu/sft-extract-5k/final   # optional continue
```

Remote notes (A10G `<instance-id>`):
- Code: `/home/ubuntu/plumb/`. Train venv: `/home/ubuntu/venv` (root-owned).
- Extract train sets: `train223.jsonl` (223) and `train.jsonl` (3881,
  same as local `forge/data/train5k.jsonl`). 3881 has 0 bench overlap.
- Adapters: `sft-extract` (223×1 @512), `sft-extract-5k` (3881×1 @512),
  `sft-extract-5k-ep2` (3881×2 @512), `sft-extract-768` (3881×1 @768),
  `sft-extract-view` (3881×1 @extract-view, buggy `:g` rendering),
  **`sft-extract-view-fixed`** (3881×1 @extract-view, fixed rendering —
  field accuracy 1.0, the one to use going forward).
- Benchmark: `/home/ubuntu/plumb/forge/data/benchmark.jsonl`. 50-task slice:
  `/tmp/bench50.jsonl` (lives in `/tmp`, regenerate with
  `head -n 50 forge/data/benchmark.jsonl > /tmp/bench50.jsonl` after any
  restart). Last eval: `/tmp/extract50-view-fixed.jsonl`.
- SSH key: `~/.ssh/plumb-diag2.pem`. Public IP changes on restart.
- Stop the instance when idle: `aws ec2 stop-instances --instance-ids <instance-id>`.

## Environment (already configured)

- **AWS**: `plumb-r1` g5.xlarge A10G 24GB, instance `<instance-id>`.
- **Modal**: profile `your-modal-profile` (L4 24GB backup for 7B). Volume
  `plumb-checkpoints`.
- **gcloud**: active account `you@example.com`, project
  `your-gcp-project`.
- uv + Python ≥3.11; macOS: `make sync` runs `chflags -R nohidden .venv`.

## Parallel repos

specula (food-label compliance — lead), suture (policy-issuance QC), habeas
(I-9 validation). Same scaffold/methodology; independently operable.
