# Plumb eval harness

Deterministic golden harness for the Plumb benchmark. Core metrics are
oracle-scored (CONTRACTS.md §2) via `plumb_forge.score`; this package loads
tasks + predictions, drives slow predictors concurrently with JSONL
checkpointing (CONTRACTS.md §6), and renders the `docs/BENCHMARK.md` table.

## Run

```
make eval                      # mock oracle predictor on the benchmark (or val fallback)
cd eval && uv run python -m plumb_eval --help
```

Subcommands:

- `score --tasks T --predictions P [--row --model NAME]` — score a predictions
  JSONL (`{task_id, verdict_json_or_null}`) against ground truth and print the
  metric table. `--row` emits a single `docs/BENCHMARK.md` row.
- `mock --tasks T --out O [--mode oracle|pass|noisy] [--workers N]` — run the
  built-in mock predictor with checkpoint/resume; `--score` also prints the
  table. `--drop-rate/--miss-rate/--phantom-rate` tune noisy mode.
- `checkpoint-resume --tasks T --out O` — demo: runs twice; the second pass
  must skip every completed id.

## Scoring (CONTRACTS.md §2)

Per task, `plumb_forge.score.score_predictions` yields `{caught, total, fp,
parsed}`: an expected exception is caught iff the predicted `(type, severity)`
matches it (severity-weighted); unmatched predicted exceptions are false
positives; a `None`/unparseable prediction is a parse miss. `summarize`
aggregates severity-weighted recall, parse rate, and false-positives-per-task;
`class_recall(MATH_ERROR)` gives arithmetic-error recall.

HIGH recall, precision, and corrected-figure exact match are computed by the
harness from the same verdicts (per task, over parsed tasks only, matching
`score_predictions` semantics). If the extended `plumb_forge.score.summarize`
later emits `precision` / `high_recall` / `corrected_figure_exact_match` keys,
those win and the harness fallback is skipped.

Corrected-figure exact match: fraction of oracle exceptions with a `corrected`
figure where some predicted exception of the same `(type, severity)` has an
identical `corrected` string.

## Concurrency + checkpointing (CONTRACTS.md §6)

`run_predictor` runs a predictor callable (real models are slow APIs) under a
`ThreadPoolExecutor`, appends `{task_id, verdict}` rows to the results JSONL
under a lock, and on resume skips task_ids already present. Real-model runs
share this path — set `--workers` accordingly.

## P5+ TODO — judge calibration (CONTRACTS.md §7, residual prose only)

Spec only; no judge code yet (implementable later):

- **Scope:** residual prose — wording/explanation quality of emitted
  exceptions. **Never for core verdicts**: PASS/FLAG and the exception set are
  deterministically oracle-scored per §2; a judge must not be used there.
- **Protocol:** pairwise comparison of two candidates' prose on the same task;
  position-swapped (each pair judged in both orders); sampling temperature 0;
  majority vote over ≥3 samples; report the preference rate with bootstrap CIs.
- **Calibration gate:** inter-rater agreement kappa ≥ 0.85 on a labeled
  golden-100 subset (below) before the judge may be used on unlabeled runs.

## Golden-100 (judge-calibration subset)

Drawn deterministically from the benchmark and disjoint from the headline
metrics: sort benchmark tasks by `task_id`, take every 10th (stride
`ceil(n/100)`, = 100 tasks for n = 1000). Seed 777 + `task_id` ordering make
the subset fully reproducible; the headline metrics in `docs/BENCHMARK.md` are
computed on the remaining tasks. Before use, verify the golden-100 is
signature-disjoint from train/val with the leak probe (CONTRACTS §5).
