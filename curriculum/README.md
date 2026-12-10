# Curriculum — Path A curriculum machinery

The curriculum package studies whether a proposer can choose useful synthetic
pay-application generation parameters. A proposer emits a parameter vector
(injection set, difficulty, schedule shape, state, and scaffold text); the
seeded forge generator renders the concrete task and the oracle gates it. The
V·D·N reward combines validity, difficulty, and novelty as described in the
code and historical decision entries.

This README is interface documentation, not evidence that a live model,
training run, cloud job, or local backend works at the current commit.

## Current status and limits

- The published Path A comparison is the committed artifact chain
  `docs/artifacts/path_a/` → `docs/PATH_A_PAIRED.json`, regenerated with
  `make path-a` and checked with `make path-a-check`.
- That comparison is post hoc and narrow: one training run per arm, unequal
  training-set sizes, and curriculum/source confounding. Read the artifact
  caveats and README Status rather than quoting this README as evidence.
- Path A is a text-policy curriculum study. It is not scan-extraction,
  frontier-model, or real pay-application evidence.
- The equal-N curriculum question is parked in `docs/PLAN-STATUS.md`.
- Training is AWS-only under `AGENTS.md`. The MLX/HF training scripts in
  `curriculum/scripts/` are historical or preparatory code, not authorization
  to train locally and not a maintained cloud runbook.
- Live local proposer backends require a user-supplied model/server and are
  untested at this commit. Cloud serving scripts may consume paid resources;
  use them only after explicit owner authorization and a fresh run record.
  `cloud/README.md` is the cloud operating document.

## Offline interface

The mock backend is the deterministic no-model baseline and is the only
backend documented here as a local offline interface:

```sh
make sync
cd curriculum
uv run python -m plumb_curriculum.cli propose --backend mock --n 4 \
  --out data/curriculum.jsonl --buffer data/buffer.jsonl
uv run python -m plumb_curriculum.cli report --in-file data/curriculum.jsonl
uv run python -m plumb_curriculum.cli sweep --rounds 1 --n 4 --backend mock \
  --out data/sweep.jsonl --buffer data/sweep-buffer.jsonl
uv run python -m pytest -q
```

`curriculum/data/`, buffers, adapters, and other `*.jsonl` outputs are local
or gitignored unless a specific artifact path is explicitly tracked. Do not
copy machine-local paths into the repository.

## CLI surfaces

- `propose` — run one proposer round and write `CurriculumRecord` rows plus a
  persistent accepted-task buffer.
- `sweep` — iterate the same propose/filter/buffer loop.
- `report` — summarize a records JSONL.
- `grow` — grow an accepted curriculum with a live proposer. `--anchor` must
  be train/deployment data, never the held-out benchmark.
- `export` — assemble accepted Ornith-proposed tasks into forge task JSONL and
  run the contamination audit against the benchmark; it refuses exact leaks.

Live backend names accepted by the proposer factory are `ollama`, `mlx`, and
`http`. They require a user-supplied model/server environment and are not part
of offline reproduction. The `mock` backend is the baseline/ablation and does
not call a model.

## Path A evidence interface

Use the reproducible artifact path, not historical prose tables:

```sh
make path-a-check
```

The check recomputes `docs/PATH_A_PAIRED.json` from committed per-task rows.
It does not train a model, call a model, or reconstruct missing adapter
evidence. Claims about the comparison must carry the artifact's caveats:
post hoc, one training seed per arm, unequal training-set sizes, benchmark-task
intervals only, and no attribution to curriculum alone.

## What not to infer

- Do not infer cloud operability from the presence of `cloud/modal_*.py` or
  serving scripts.
- Do not infer training authorization from the presence of MLX/HF training
  scripts.
- Do not use the benchmark as a curriculum-growth anchor.
- Do not report proposal counts or reward values as evidence unless they come
  from a committed artifact with its seeds and caveats.
