PY ?= uv run
export UV_NO_EDITABLE ?= 1

BENCH := forge/data/benchmark.jsonl
BENCH_FALLBACK := forge/data/val.jsonl

.PHONY: sync validate study bench bench-gen eval train rebuild floors floors-check path-a path-a-check status status-check contamination-audit

# `chflags` exists only on macOS (it un-hides .venv for Finder/iCloud); on
# Linux the unconditional call made `make sync` fail on its first line.
UNHIDE := if [ "$$(uname)" = "Darwin" ]; then chflags -R nohidden .venv; fi
export UV_PYTHON ?= 3.12

# No leading `-`: a failing suite must fail the target. Before this, model/,
# eval/ and curriculum/ failures were ignored and `make validate` exited 0.
sync:
	cd forge && uv sync --no-editable --extra dev --reinstall-package plumb-forge && $(UNHIDE)
	cd model && uv sync --no-editable --extra dev --reinstall-package plumb-forge && $(UNHIDE)
	cd eval && uv sync --no-editable --extra dev --reinstall-package plumb-forge && $(UNHIDE)
	cd curriculum && uv sync --no-editable --extra dev --reinstall-package plumb-forge --reinstall-package plumb-model && $(UNHIDE)

validate:
	cd forge && uv run python -m pytest -q
	cd model && uv run python -m pytest -q
	cd eval && uv run python -m pytest -q
	cd curriculum && uv run python -m pytest -q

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

bench: bench-gen
	cd model && $(PY) python -m plumb_model.benchmark_eval --tasks-file ../$(BENCH)

curriculum:
	cd curriculum && $(PY) python -m plumb_curriculum.cli propose --backend mock --n 40

curriculum-live:
	cd curriculum && $(PY) python -m plumb_curriculum.cli propose --backend ollama --n 10

curriculum-report:
	cd curriculum && $(PY) python -m plumb_curriculum.cli report --in-file data/curriculum.jsonl

# Model-free floors and instrument controls -> docs/FLOORS.json (~70 s).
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
