# Plumb — Benchmark Report

_Current state (2026-08-18): oracle ceiling validated end-to-end; live frontier
rows recorded via real API keys on a 100-task sample. Plumb's trained model
row populates after P3 SFT / P6 head-to-head._

| Model | Severity-w. recall | HIGH recall | Precision | Parse |
|---|---|---|---|---|
| **Oracle ceiling (harness self-check)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **Plumb (Qwen3.8-27B QLoRA + RLVR)** | — | — | — | — |
| Qwen3.8-2.4T-A95B (frontier) | — | — | — | — |
| DeepSeek v4-flash (frontier, text-mode) | 0.458 | 0.480 | 0.132 | 0.97 |
| Base Qwen3.8-27B (zero-shot) | — | — | — | — |
| gpt-4o (OpenAI vision, reference) | 0.146* | 0.239* | 0.116* | 1.00* |

_DeepSeek = full 1000-task benchmark (seed 777), live via paid key, thinking
disabled, text serialization. gpt-4o = *100-task sample (full run not
completed). Both run the identical system prompt + scorer. High FP/task
(DeepSeek 11.8) reflects phantom exceptions — the gap Plumb's
verifier-driven RLVR targets._

_Sample = first 100 benchmark tasks (seed 777). DeepSeek: text-mode
serialization + thinking disabled; gpt-4o: image input via the OpenAI key
(no Qwen/Qwen3.8-2.4T-A95B endpoint is reachable with the available keys).
Both run through the identical system prompt + scorer. High FP/task (DeepSeek
12.1, gpt-4o 2.4) reflects phantom exceptions — the gap Plumb's verifier-driven
RLVR targets._

_Oracle ceiling = ground-truth predictions; validates the harness + scorer
(83 tests green) on the 1000-task benchmark before any model runs. Precision,
HIGH recall, and corrected-figure exact match come from
`plumb_forge.score.summarize` (see `docs/DECISIONS.md` 2026-08-18 P1 entries)._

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
