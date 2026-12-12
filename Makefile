PY ?= uv run
export UV_NO_EDITABLE ?= 1

BENCH := forge/data/benchmark.jsonl
BENCH_FALLBACK := forge/data/val.jsonl

.PHONY: sync lint validate reproduce study bench bench-gen eval train rebuild floors floors-check path-a path-a-check path-a-rescore novelty-saturation novelty-saturation-check status status-check contamination-audit bench-gen-v03 gap gap-check trained-baseline-data trained-baseline-train trained-baseline trained-baseline-check lm-prompts lm-generate lm-row lm-row-check v04 v04-check bench-gen-v04 bench-gen-v05 leak-audit leak-audit-check leak-audit-generate leak-audit-verify-tables lm-controls lm-controls-check lm-pilot-prompts decisions-index decisions-index-check red-team red-team-check v06-freeze v06-dry-run v06-generate-audit v06-validate v06-leak v06-comparator v06-train-constant v06-prepare-model v06-frame-comparator v06-terminal-verdict v06-report v06-evidence-verify v06-evidence-extract v06-corrective-artifacts hub-publish hub-check priced priced-check v07-freeze v07-data v07 v07-check v07-draft v07-manifest

# `chflags` exists only on macOS (it un-hides .venv for Finder/iCloud); on
# Linux the unconditional call made `make sync` fail on its first line.
UNHIDE := if [ "$$(uname)" = "Darwin" ]; then chflags -R nohidden .venv; fi
export UV_PYTHON ?= 3.12

PKGS := forge model eval curriculum
# Every committed-artifact freshness check in one list. v06-evidence-verify
# runs from committed inputs and immutable v06-frozen-code source with --no-log:
# the verifier's default log carries timestamps/runtime and is intentionally not
# a freshness artifact. v07-check is outside while prefreeze: it must fail closed
# until owner/AWS/tag inputs and registered rows exist, and eval/tests/test_v07.py
# pins that refusal.
CHECKS := floors-check path-a-check novelty-saturation-check gap-check trained-baseline-check lm-row-check \
          v04-check lm-controls-check leak-audit-check priced-check decisions-index-check \
          red-team-check v06-evidence-verify
# Checks whose correctness depends on live external state are not part of
# offline reproduction. Keep this list exact; adding an entry requires a
# reason as concrete as hub-check's network-dependent hosted-pin lookup.
EXTERNAL_CHECKS := hub-check
# Dry-run task count is a harness smoke parameter only; the production default stays six.
V06_DRY_N ?= 6

# No leading `-`: a failing suite must fail the target. Before this, model/,
# eval/ and curriculum/ failures were ignored and `make validate` exited 0.
sync:
	cd forge && uv sync --no-editable --extra dev --reinstall-package plumb-forge && $(UNHIDE)
	cd model && uv sync --no-editable --extra dev --reinstall-package plumb-forge && $(UNHIDE)
	cd eval && uv sync --no-editable --extra dev --reinstall-package plumb-forge && $(UNHIDE)
	cd curriculum && uv sync --no-editable --extra dev --reinstall-package plumb-forge --reinstall-package plumb-model && $(UNHIDE)

lint:
	@for p in $(PKGS); do (cd $$p && uv run --extra dev ruff check . && uv run --extra dev mypy) || exit 1; done

validate: lint
	cd forge && uv run --extra dev python -m pytest -q
	cd model && uv run --extra dev python -m pytest -q
	cd eval && uv run --extra dev python -m pytest -q
	cd curriculum && uv run --extra dev python -m pytest -q

reproduce: sync validate
	$(MAKE) $(CHECKS) status-check
	git diff --exit-code -- docs artifacts README.md

study: rebuild
	cd forge && $(PY) python -m plumb_forge.cli pilot --seed 7 --n 400

train:
	cd model && $(PY) python -m plumb_model.train --data ../$(BENCH)

train-smoke:
	cd model && $(PY) python -m plumb_model.train --data ../$(BENCH) --smoke

# UV_NO_EDITABLE=1 (line 2) installs a BUILT WHEEL, not the source tree, and
# `uv run` will happily serve a stale cached wheel after a source edit. That
# silently regenerated the benchmark from pre-fix render_app code once already
# (2026-08-23). Any target that generates data must force the rebuild first.
rebuild:
	cd forge && uv sync --no-editable --extra dev --reinstall-package plumb-forge

bench-gen: rebuild
	cd forge && $(PY) python -m plumb_forge.cli benchmark --seed 777 --n 1000 --out data/benchmark.jsonl

# Position twin of the benchmark (v0.3): same seed, same tasks, same gold
# types; injection lines drawn from a separate stream (position seed 303).
bench-gen-v03: rebuild
	cd forge && $(PY) python -m plumb_forge.cli benchmark --seed 777 --n 1000 --position-seed 303 --out data/benchmark.v0.3.jsonl

# Cue twin of v0.3 (v0.4, docs/DECISIONS.md R13): cue seed 404.
bench-gen-v04: rebuild
	cd forge && $(PY) python -m plumb_forge.cli benchmark --seed 777 --n 1000 --position-seed 303 --cue-seed 404 --out data/benchmark.v0.4.jsonl

# Narrow-band cue twin (v0.5, docs/DECISIONS.md R15): the v0.4 streams and
# draws, 5% gaps.
bench-gen-v05: rebuild
	cd forge && $(PY) python -m plumb_forge.cli benchmark --seed 777 --n 1000 --position-seed 303 --cue-seed 404 --cue-version 0.5 --out data/benchmark.v0.5.jsonl

bench: bench-gen
	cd model && $(PY) python -m plumb_model.benchmark_eval --tasks-file ../$(BENCH)

curriculum:
	cd curriculum && $(PY) python -m plumb_curriculum.cli propose --backend mock --n 40

curriculum-live:
	cd curriculum && $(PY) python -m plumb_curriculum.cli propose --backend ollama --n 10

curriculum-report:
	cd curriculum && $(PY) python -m plumb_curriculum.cli report --in-file data/curriculum.jsonl

# Model-free floors and instrument controls on benchmark v0.2 and its position
# twin v0.3 -> docs/FLOORS.json (~160 CPU-s: both files are rendered).
floors:
	cd eval && uv run python scripts/floors.py

floors-check:
	cd eval && uv run python scripts/floors.py --check

# Path A point estimates, intervals and paired differences from the committed
# per-task rows -> docs/PATH_A_PAIRED.json. No network, no model.
path-a:
	cd curriculum && uv run python scripts/reproduce_path_a.py

path-a-check:
	cd curriculum && uv run python scripts/reproduce_path_a.py --check

# Offline novelty-saturation measurement fixture (R54). Deterministic
# generator/proposal analysis only: no training, inference, OCR, endpoint, or
# N=18 train/eval cell. The artifact records that the historical live-proposer
# 184-row buffer is absent rather than fabricating it.
novelty-saturation:
	cd curriculum && uv run python scripts/novelty_saturation.py
novelty-saturation-check:
	cd curriculum && uv run python scripts/novelty_saturation.py --check

# Fail-closed skeleton until verified adapter pins and approved Apple/MLX execution exist.
path-a-rescore:
	cd curriculum && uv run python scripts/path_a_rescore.py

# Shortcut gap (v0.2 minus v0.3) for every model-free predictor, with
# positive and negative controls -> docs/SHORTCUT_GAP.json. The two benchmark
# files are cached under forge/data and re-verified (content digest against
# docs/FLOORS.json, stored gold against the oracle) on every read.
gap:
	cd eval && uv run python scripts/shortcut_gap.py --data-dir ../forge/data
gap-check:
	cd eval && uv run python scripts/shortcut_gap.py --data-dir ../forge/data --check

# Benchmark v0.4, the cue twin of v0.3 (docs/DECISIONS.md R13): presence
# cues, single-field thresholds, pairing, rounding -> docs/V04.json.
v04:
	cd eval && uv run python scripts/v04_audit.py --data-dir ../forge/data
v04-check:
	cd eval && uv run python scripts/v04_audit.py --data-dir ../forge/data --check

# Locally trained baseline (docs/DECISIONS.md R8/R9). `-data` and `-train`
# regenerate the stored predictions; `-train` needs torch, pinned in the
# eval package's optional `torch` extra. TORCH_PY may still point at another
# controlled interpreter when needed, e.g.
#   make trained-baseline-train TORCH_PY=/path/to/venv/bin/python
# `trained-baseline` and `-check` only re-score the committed predictions
# (numpy, no torch, no training).
TORCH_PY ?= uv run --extra torch python
trained-baseline-data:
	cd eval && uv run python scripts/trained_baseline.py data
trained-baseline-train:
	cd eval && TORCH_PY="$(TORCH_PY)" sh scripts/train_cells.sh
trained-baseline:
	cd eval && uv run python scripts/trained_baseline.py aggregate --data-dir ../forge/data
trained-baseline-check:
	cd eval && uv run python scripts/trained_baseline.py aggregate --data-dir ../forge/data --check

# Zero-shot open-weights language-model rows (docs/DECISIONS.md R10/R11).
# `lm-prompts` writes the prompt files (no gold in them). `lm-generate`
# calls a local GGUF model and needs llama-cpp-python, pinned in the eval
# package's optional `llm` extra. The model file is external; LLM_PY may still
# point at another controlled interpreter when needed, e.g.
#   make lm-generate LLM_PY=/path/venv/bin/python MODEL=qwen2.5-0.5b-instruct-q4_k_m \
#        GGUF=/path/qwen2.5-0.5b-instruct-q4_k_m.gguf MODEL_ID=repo@revision:file
# `lm-row` and `lm-row-check` re-parse and re-score the committed raw
# completions (no model, no network).
LLM_PY ?= uv run --extra llm python
LM_DIR ?= $(CURDIR)/forge/data/lm
lm-prompts:
	cd eval && uv run python scripts/lm_zero_shot.py prepare --out-dir $(LM_DIR)
lm-generate:
	cd eval && $(LLM_PY) scripts/lm_generate.py --prompts $(LM_DIR)/prompts.$(MODEL).jsonl \
	  --out $(LM_DIR)/completions.$(MODEL).jsonl --gguf $(GGUF) --model-id $(MODEL_ID)
lm-row:
	cd eval && uv run python scripts/lm_zero_shot.py aggregate
lm-row-check:
	cd eval && uv run python scripts/lm_zero_shot.py aggregate --check

# Answer-independent controls for the model rows (post hoc) and the
# prompt / model-family pilot (docs/DECISIONS.md R15 A, D) ->
# docs/LM_CONTROLS.json. Re-parses committed raw completions; no model.
# `lm-pilot-prompts` writes the pilot prompt files for `lm_generate.py`.
lm-pilot-prompts:
	cd eval && uv run python scripts/lm_pilot.py prepare --data-dir ../forge/data --out-dir $(LM_DIR)/pilot
lm-controls:
	cd eval && uv run python scripts/lm_controls.py report --data-dir ../forge/data
lm-controls-check:
	cd eval && uv run python scripts/lm_controls.py report --data-dir ../forge/data --check


# PLUMB-V07-CONFIRM harness. These are governance interfaces, not evidence:
# prefreeze they fail closed. `v07-data` depends on `rebuild` for the same
# stale-wheel reason as every generating target, but still refuses until the
# pushed freeze tag, seeds artifact, pinned Ornith file and freeze exist.
v07-draft:
	cd eval && uv run python scripts/v07.py draft
v07-freeze:
	cd eval && uv run python scripts/v07.py freeze $(if $(PAYLOAD),--payload $(PAYLOAD),) --out ../artifacts/v07/freeze.json
v07-data: rebuild
	cd eval && uv run python scripts/v07.py data --seeds ../artifacts/v07/seeds.json --data-dir ../forge/data/v07 $(if $(ORNITH_FILE),--ornith-file $(ORNITH_FILE),)
v07:
	cd eval && uv run python scripts/v07.py report --data-dir ../forge/data/v07
v07-check:
	cd eval && uv run python scripts/v07.py report --data-dir ../forge/data/v07 --check
v07-manifest:
	cd eval && uv run python scripts/v07.py manifest

# Dollars and reviewer hours per form for every priceable row. Wage inputs
# are BLS-sourced through the exact access path recorded in docs/PRICED.json;
# pricing never imputes missing exception identities.
priced:
	cd eval && uv run python scripts/priced.py report --data-dir ../forge/data
priced-check:
	cd eval && uv run python scripts/priced.py report --data-dir ../forge/data --check

decisions-index:
	python3 eval/scripts/decisions_index.py
decisions-index-check:
	python3 eval/scripts/decisions_index.py --check

red-team:
	python3 eval/scripts/red_team.py
red-team-check:
	python3 eval/scripts/red_team.py --check

# Multi-seed held-out leak audit of v0.4 and v0.5 (docs/DECISIONS.md R15 B)
# -> docs/LEAK_SEEDS.json, from the per-seed feature tables under
# docs/artifacts/leak_seeds/. `-generate` writes missing tables (about 110
# CPU-seconds each, 20 tables); `-check` rebuilds the report and regenerates
# the first 20 forms of every table; `-verify-tables` regenerates all 20,000
# forms.
leak-audit-generate:
	cd eval && uv run python scripts/leak_audit.py generate
leak-audit:
	cd eval && uv run python scripts/leak_audit.py report
leak-audit-check:
	cd eval && uv run python scripts/leak_audit.py report --check
leak-audit-verify-tables:
	cd eval && uv run python scripts/leak_audit.py verify-tables

eval:
	@if [ -f $(BENCH) ]; then T=../$(BENCH); else echo "note: $(BENCH) missing; using $(BENCH_FALLBACK)"; T=../$(BENCH_FALLBACK); fi; \
	cd eval && uv run python -m plumb_eval mock --tasks "$$T" --out ../forge/data/results.jsonl --mode oracle --workers 8 \
	&& uv run python -m plumb_eval score --tasks "$$T" --predictions ../forge/data/results.jsonl

# README status block, rendered from docs/*.json. Never edit it by hand.
status:
	cd eval && uv run python scripts/render_status.py
status-check:
	cd eval && uv run python scripts/render_status.py --check

# False alarms + planted leaks for the contamination monitor ->
# docs/CONTAMINATION_AUDIT.json. Needs the published train files, e.g.
#   make contamination-audit TRAIN="--train blended=/path/train_blended.jsonl"
contamination-audit:
	cd forge && uv run python scripts/contamination_audit.py $(TRAIN)

# v0.6 scan-multidoc lane (R28). Freeze/harness are committed before model
# inference. Generation is parallelized over at most four nice-10 workers on
# the shared VM. Raw images and model weights stay local/ignored.
v06-freeze:
	cd forge && uv run python -m plumb_forge.v06_cli freeze --out ../artifacts/v06/freeze.json
v06-dry-run:
	cd forge && uv run python -m plumb_forge.v06_cli dry-run --n $(V06_DRY_N)
v06-generate-audit:
	cd forge && uv run python -m plumb_forge.v06_cli generate-audit --procs 4
v06-validate:
	cd forge && uv run python -m plumb_forge.v06_cli validate
v06-leak:
	cd forge && uv run python -m plumb_forge.v06_cli leak
v06-comparator:
	cd forge && uv run python -m plumb_forge.v06_cli comparator --n 400
v06-train-constant:
	cd forge && uv run python -m plumb_forge.v06_cli train-constant --n 1000
v06-prepare-model:
	cd forge && uv run python -m plumb_forge.v06_cli prepare-model

v06-frame-comparator:
	cd forge && uv run python -m plumb_forge.v06_cli frame-comparator
v06-terminal-verdict:
	cd forge && uv run python -m plumb_forge.v06_cli terminal-verdict
v06-report:
	cd forge && uv run python scripts/v06_report.py
v06-evidence-verify:
	cd forge && uv run --extra dev python ../forge/scripts/v06_evidence.py verify --no-log
v06-evidence-extract:
	cd forge && uv run --extra dev python ../forge/scripts/v06_evidence.py extract
v06-corrective-artifacts:
	cd forge && uv run --extra dev python ../forge/scripts/v06_corrective_artifacts.py

# Manual Hugging Face publication/check targets for issue #25. They are not
# part of reproduce: publication writes externally and checking real pins uses
# the network. Neither target may invent revisions or sha256 values.
hub-publish:
	@if [ -z "$(PLAN)" ]; then \
		echo "REFUSED: set PLAN=path/to/plan.json; no default publication plan exists"; exit 2; \
	fi
	@if [ "$(YES)" != "1" ]; then \
		echo "REFUSED: set YES=1 only after owner authorization for Hugging Face writes"; exit 2; \
	fi
	@plan="$$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$(PLAN)")"; \
	cd model && uv run --extra ml python ../scripts/hub_publish.py --plan "$$plan" --yes
hub-check:
	cd model && uv run --extra ml python ../scripts/hub_check.py

# R46 canonical OCR evidence environment. Build uses committed HEAD bytes and
# refuses byte/hash substitution of the pinned runtime ingredients.
canonical-ocr-image:
	bash scripts/ci/build_ocr_canonical.sh

canonical-ocr-evidence:
	bash scripts/ci/run_ocr_canonical.sh
