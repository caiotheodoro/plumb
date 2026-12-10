# Plumb eval harness

Deterministic golden harness for the Plumb benchmark. Core metrics are
oracle-scored under `CONTRACTS.md` §2 via `plumb_forge.score`; this package
loads task and prediction JSONL files, runs predictors with checkpointing, and
renders metric tables.

This README is the operational interface document. It does not claim that any
cloud or model path was run at the current commit.

## Fresh checkout: generate data before `make eval`

`forge/data/` is gitignored, so a fresh checkout normally has neither
`forge/data/benchmark.jsonl` nor the validation fallback. Generate the small
local split first:

```sh
make sync
make study
cd forge && uv run python -m plumb_forge.cli split
cd .. && make eval
```

`make eval` is a fast oracle-predictor smoke path. It uses
`forge/data/benchmark.jsonl` when present and otherwise falls back to
`forge/data/val.jsonl`; it is not benchmark evidence. To generate the held-out
benchmark itself, run `make bench-gen` after the train split exists.

The direct CLI is:

```sh
cd eval && uv run python -m plumb_eval --help
```

Subcommands:

- `score --tasks T --predictions P [--row --model NAME]` — score a prediction
  JSONL against the task file and print the metric table. `--row` emits one
  table row.
- `mock --tasks T --out O [--mode oracle|pass|noisy] [--workers N]` — run the
  built-in mock predictor with checkpoint/resume; `--score` also prints the
  table. `--drop-rate/--miss-rate/--phantom-rate` tune noisy mode.
- `checkpoint-resume --tasks T --out O` — runs twice; the second pass must skip
  every completed id.

## External prediction JSONL contract

`score` expects one JSON object per line in this shape:

```json
{
  "task_id": "task-id-from-the-task-file",
  "benchmark_version": "0.2",
  "verdict": {
    "verdict": "FLAG",
    "exceptions": [
      {
        "type": "MATH_ERROR",
        "severity": "HIGH",
        "line": "Concrete - Foundation",
        "observed": "this-period 1,250; cumulative 9,750; prior 8,250",
        "corrected": "this-period 1,500",
        "citation": "G703 line 4",
        "correction": "restate this-period as 1,500"
      }
    ]
  }
}
```

Exact rules:

- `task_id` must be a non-empty string. `benchmark_version` must equal the
  single version of the task file being scored. The example above shows the
  current default version; twin files can carry another version. Unstamped or
  mismatched rows are refused.
- The prediction payload key is literally `verdict`. It may be a verdict
  object, a JSON string encoding that object, or `null`. There is no
  `verdict_json_or_null` key. Writers should include the key explicitly; the
  loader treats an absent key the same as `null`.
- A verdict object must use `PASS` or `FLAG` and every exception object must
  carry all seven fields shown above. Out-of-vocabulary or schema-invalid
  output is a parse miss, not a repaired prediction.
- `null` also represents a parse miss. A task with no prediction row is a
  miss; unknown or duplicate prediction `task_id` rows are input errors.
- Rows may carry additional fields, but the scoring CLI reads only these
  fields. Additional fields are not evidence unless a separate artifact
  contract defines them.

Rows written by `run_predictor` carry the same schema. Resume refuses malformed,
duplicate, foreign, unstamped, or wrongly stamped cache rows; it never mixes
gold versions silently.

## Current scorer semantics (CONTRACTS.md §2)

The implementation version is `plumb_forge.score.SCORER_VERSION`. At this
commit it is scorer 3.

Per task, an expected exception is caught for recall when the prediction
contains its type; HIGH-severity expected exceptions also require HIGH
severity. Every expected exception remains in the denominator even when the
prediction is unparseable. Aggregate severity-weighted recall and HIGH recall
are severity-weighted ratios.

Precision is scorer 2's one-to-one count ratio: each predicted exception can
match at most one expected exception of the same type (and, for HIGH expected
exceptions, the same severity); unmatched predictions are false positives.
Scorer 3 serializes aggregate precision as JSON `null` when no predictions are
emitted, because that ratio is undefined. `n_emitted` is emitted beside it.

Corrected-figure exact match is also severity-weighted. For an expected
exception, at least one same-type candidate — with matching severity when the
expected exception is HIGH — must have a compatible `corrected` figure. Numeric
figures are canonicalized and compared with the implementation tolerance;
non-numeric strings must match after stripping whitespace.

Within a parseable prediction, `line`, `observed`, `citation`, `correction`,
and whether the verdict string is correct do not affect the core
recall/precision table. An out-of-vocabulary verdict string still makes the
whole prediction a parse miss at the validation seam. In particular, the core
scorer can pay a right type on the wrong line. Additive located scoring lives
in `score_located` / `summarize_located`: it requires type, severity, and line
equality up to case/whitespace; it also reports verdict-field accuracy and
whether the verdict string agrees with the emitted exception list.

Known zero-denominator limitation at this commit: scorer 3 corrected only
zero-emission precision. Severity-weighted recall, HIGH recall,
corrected-figure exact match, class recall, and located recall still serialize
as `1.0` when their denominator is empty. Treat those values as undefined
legacy behavior, not demonstrated perfection. Verdict accuracy is derived from
whether exceptions were emitted; it does not read the predicted verdict string.
The separate verdict-field metrics do read that string.

The harness table also reports parse rate, false positives per task, task
counts, and the gold benchmark version. `class_recall(MATH_ERROR)` is the
arithmetic-error recall row: its denominator counts tasks whose gold contains
that class, and a task counts as caught when the prediction contains that
class anywhere.

## Concurrency and checkpointing

`run_predictor` runs a predictor callable under a `ThreadPoolExecutor`,
appends one stamped row per completed task under a lock, and skips completed
ids on resume. A predictor returning malformed output produces a null parse
miss. A predictor that raises is a harness failure: no model row is written
for that task and the exception propagates after the remaining workers finish.

## Judge calibration: unimplemented contract note

`CONTRACTS.md` §7 reserves pairwise judge calibration for residual prose only.
No judge implementation or golden-100 calibration artifact exists in this
commit. Judges must never replace deterministic scoring of PASS/FLAG or the
exception set.
