#!/bin/sh
# Parallel driver for the four trained-baseline cells (arch x train).
#
# Correctness contract: a child training process that fails must fail the
# driver. POSIX `wait` with no operands exits 0 once every child has
# finished *however the children exited* — so the previous Makefile recipe
# (`cmd & ...; wait`) exited 0 even when all four training cells crashed,
# and `aggregate` would then run on missing or stale prediction files as if
# training had succeeded. Each child is waited individually here and any
# nonzero exit propagates.
#
# TORCH_PY: command with torch installed (word splitting is intentional).
# trained_baseline.py train needs it; the pinned default is eval's optional
# torch extra. Invoked from the eval/ directory, same as the Makefile recipe
# it serves.
set -u

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$here/.." || exit 2
TORCH_PY=${TORCH_PY:-uv run --extra torch python}

pids=""
for a in pos nopos; do
  for t in fixed random; do
    $TORCH_PY scripts/trained_baseline.py train --arch "$a" --train "$t" &
    pids="$pids $!"
  done
done

fail=0
for pid in $pids; do
  if ! wait "$pid"; then
    echo "train_cells: training child pid $pid exited nonzero" >&2
    fail=1
  fi
done

if [ "$fail" -ne 0 ]; then
  echo "train_cells: at least one training cell failed; refusing to report success" >&2
  exit 1
fi
exit 0
