# Plumb — Benchmark Report

_Current state (2026-08-23): oracle ceiling validated end-to-end; the only
evidence-backed live frontier rows are 100-task samples. Plumb's trained-model
row is still empty — the 7B extract-then-verify adapter has not been scored on
the official `render_app` scan (see the note below the table)._

| Model | Severity-w. recall | HIGH recall | Precision | Parse | N |
|---|---|---|---|---|---|
| **Oracle ceiling (harness self-check)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 1000 |
| **Plumb (Qwen3.8-27B QLoRA + RLVR)** | — | — | — | — | — |
| Qwen3.8-2.4T-A95B (frontier) | — | — | — | — | — |
| DeepSeek v4-flash (frontier, text-mode) | 0.520 | 0.500 | 0.136 | 0.97 | 100 |
| Base Qwen3.8-27B (zero-shot) | — | — | — | — | — |
| gpt-4o (OpenAI vision, reference) | 0.146 | 0.239 | 0.116 | 1.00 | 100 |

_Both frontier rows = first 100 benchmark tasks (seed 777), identical system
prompt + scorer. DeepSeek: text-mode full-precision serialization, thinking
disabled (its API rejects `image_url`). gpt-4o: image input via the OpenAI key
— no `Qwen/Qwen3.8-2.4T-A95B` endpoint is reachable with the available keys.
FP/task: DeepSeek 12.1, gpt-4o 2.4. Those phantom exceptions are the gap
Plumb targets. Source: `docs/DECISIONS.md` 2026-08-18 P6 frontier gate entry._

> **All image-scored rows invalidated (2026-08-23, Round 3).** `render_app`
> printed money with `:g`, so 27,607 / 32,112 (86.0%) of the money fields on
> the official scan were rendered below the 0.005 scoring tolerance and 1,024
> (3.19%) in scientific notation. Any row scored from that image measures the
> render, not the model. **gpt-4o's 0.146 is such a row** — it is a floor, not
> a capability estimate. DeepSeek's row is *not* affected: it runs text-mode
> via `_payload_text`, which has used `f"{v:.2f}"` ("full currency precision,
> no %g truncation", `benchmark_eval.py:230`) since 2026-08-18. So the
> head-to-head was structurally unfair — the text model got clean numbers
> while the vision model got a corrupted image. The scan is fixed and the
> benchmark regenerated; both frontier rows need re-running before any
> comparison is quoted.

> **Unverified figures withdrawn (2026-08-23).** This table previously carried
> a DeepSeek row of 0.458 / 0.480 / 0.132 / 0.97 labeled "full 1000-task
> benchmark, FP/task 11.8", contradicted two paragraphs later by a 100-task
> caption. CONTRACTS.md requires a DECISIONS.md entry with evidence for any
> such change; no entry, predictions JSONL, or any other artifact for a
> 1000-task DeepSeek run exists anywhere in the repo — the string `0.458`
> occurs in this file and nowhere else. The row now shows the run that does
> have evidence. If the 1000-task artifacts turn up, restore the row **with**
> a DECISIONS entry.

_Oracle ceiling = ground-truth predictions; validates the harness + scorer on
the 1000-task benchmark before any model runs (103 tests green: 75 model /
21 forge / 7 eval). Precision, HIGH recall, and corrected-figure exact match
come from `plumb_forge.score.summarize` (see `docs/DECISIONS.md` 2026-08-18
P1 entries)._

## How to run

1. **Generate the benchmark** (held-out, seed 777, ~1,000 tasks →
   `forge/data/benchmark.jsonl`):
   ```
   make bench-gen
   ```
   Contamination: train/benchmark overlap = 0 (signature-disjoint); the leak
   probe ROC check runs under `make validate`.

2. **Smoke the harness** with a mock oracle predictor (no model needed):
   ```
   make eval
   ```
   Writes mock predictions to `forge/data/results.jsonl` and prints the metric
   table. Exercises the CONTRACTS §6 concurrent, checkpointed path.

3. **Score real models**:
   ```
   make bench
   ```
   Runs `plumb_model.benchmark_eval --tasks-file ../forge/data/benchmark.jsonl`
   (skips with a note until the model workstream provisions it). The run writes
   a predictions JSONL (`{task_id, verdict_json_or_null}`); score it per model:
   ```
   cd eval && uv run python -m plumb_eval score \
     --tasks ../forge/data/benchmark.jsonl \
     --predictions <preds>.jsonl --row --model "Plumb (Qwen3.8-27B QLoRA + RLVR)"
   ```

4. Fill the table above with one `--row` line per model.

Run book: `make bench-gen` → `make bench` (real models, model workstream) /
`make eval` (harness smoke, runs today). Benchmark canonical location:
`forge/data/benchmark.jsonl`. Predictions/checkpoints append to a JSONL and
resume (CONTRACTS §6). Frontier models require keys in `.env`:
`DEEPSEEK_API_KEY` + `DEEPSEEK_BASE_URL` (text-only, thinking disabled) and
`QWEN_API_KEY` + `QWEN_BASE_URL` (vision; the current OpenAI key serves OpenAI
models — set `OPENAI_MODEL` to pick one, e.g. `gpt-4o`).
