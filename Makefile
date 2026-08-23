PY ?= uv run
export UV_NO_EDITABLE ?= 1

BENCH := forge/data/benchmark.jsonl
BENCH_FALLBACK := forge/data/val.jsonl

.PHONY: sync validate study bench bench-gen eval train rebuild

sync:
	cd forge && uv sync --no-editable --extra dev && chflags -R nohidden .venv
	- cd model && uv sync --no-editable --extra dev && chflags -R nohidden .venv
	- cd eval && uv sync --no-editable --extra dev && chflags -R nohidden .venv
	- cd curriculum && uv sync --no-editable --extra dev && chflags -R nohidden .venv

validate:
	cd forge && uv run python -m pytest -q
	- cd model && uv run python -m pytest -q
	- cd eval && uv run python -m pytest -q
	- cd curriculum && uv run python -m pytest -q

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

eval:
	@if [ -f $(BENCH) ]; then T=../$(BENCH); else echo "note: $(BENCH) missing; using $(BENCH_FALLBACK)"; T=../$(BENCH_FALLBACK); fi; \
	cd eval && uv run python -m plumb_eval mock --tasks "$$T" --out ../forge/data/results.jsonl --mode oracle --workers 8 \
	&& uv run python -m plumb_eval score --tasks "$$T" --predictions ../forge/data/results.jsonl
