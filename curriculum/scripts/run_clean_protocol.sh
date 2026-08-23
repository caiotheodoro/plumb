#!/usr/bin/env bash
# Clean equal-N protocol: grow (train prior, mix constraint, novelty floor),
# assemble, train, eval, bootstrap CIs. Waits until final_run releases Metal.
set -euo pipefail
cd /Users/caiotheodoro/Documents/personal/plumb/curriculum
export PYTHONPATH=src:../forge/src:../model/src
export PYTHONUNBUFFERED=1
PY="uv run --python .venv/bin/python"
LOG="${TMPDIR:-/tmp}/plumb-clean-protocol.log"
FINAL_LOG="/var/folders/w3/f33vv59j1clcqpb54d17c4b40000gn/T/opencode/final_run.log"

echo "===== WAIT FOR GPU $(date) ====="
idle=0
while true; do
  if grep -q "ALL FINAL RUNS DONE" "$FINAL_LOG" 2>/dev/null; then
    echo "final_run complete"
    break
  fi
  # if the log has not been written in 8 minutes, assume the job died
  if [[ -f "$FINAL_LOG" ]]; then
    now=$(date +%s)
    mod=$(stat -f %m "$FINAL_LOG")
    age=$((now - mod))
    echo "final_run log age ${age}s"
    if [[ $age -gt 480 ]]; then
      echo "final_run log idle >8min; proceeding $(date)"
      break
    fi
  fi
  sleep 30
done

echo "===== GROW mix-constrained (ollama + train prior) $(date) ====="
$PY -m plumb_curriculum.cli grow --n 250 --backend ollama --model ornith-9b-q4 \
  --base-seed 700000 --anchor ../forge/data/train.jsonl --novelty-floor 0.3 \
  --policy linear-at --buffer data/buffer-mix.jsonl

echo "===== ERROR PROFILE: eval handseeded 1.7B on TRAIN sample $(date) ====="
if [[ ! -f data/eval/eval-train-sample.json ]]; then
  $PY python scripts/mlx_eval_text.py \
    --adapter adapters/text-handseeded \
    --eval-file data/eval/train-sample-80.jsonl \
    --run train-sample --limit 80 --out-dir data/eval
fi
$PY python scripts/build_error_profile.py \
  --eval data/eval/eval-train-sample.json \
  --out data/error-profile.json

echo "===== GROW error-targeted $(date) ====="
$PY -m plumb_curriculum.cli grow --n 250 --backend ollama --model ornith-9b-q4 \
  --base-seed 800000 --anchor ../forge/data/train.jsonl --novelty-floor 0.3 \
  --error-profile data/error-profile.json --buffer data/buffer-error.jsonl

echo "===== ASSEMBLE equal-N $(date) ====="
if ! $PY python scripts/assemble_equal_n.py --novelty-floor 0.3 --seed 7 --min-n 16; then
  echo "min-N missed; dropping undersized sources and retrying"
  $PY python scripts/assemble_equal_n.py --novelty-floor 0.3 --seed 7 --min-n 16 --drop-below 16
fi

echo "===== TRAIN + EVAL equal-N curricula $(date) ====="
for name in handseeded naive mix error mockanchored blend; do
  if [[ ! -d data/text-eq-$name ]]; then
    echo "skip missing data/text-eq-$name"
    continue
  fi
  echo "===== TRAIN eq-$name $(date) ====="
  $PY python scripts/mlx_train_text.py \
    --data-dir data/text-eq-$name --out-dir adapters/text-eq-$name \
    --epochs 8 --batch-size 1 --grad-checkpoint
  echo "===== EVAL eq-$name $(date) ====="
  $PY python scripts/mlx_eval_text.py \
    --adapter adapters/text-eq-$name --eval-file data/eval/benchmark.jsonl \
    --run eq-$name --limit 1000
  $PY python scripts/intervals.py \
    --eval data/eval/eval-eq-$name.json \
    --out data/eval/intervals-eq-$name.json
done

echo "===== COMPARE $(date) ====="
$PY python scripts/compare_curricula.py --eval-dir data/eval \
  --runs eq-handseeded eq-naive eq-mix eq-error eq-mockanchored eq-blend \
  --json-out data/eval/equalN-clean-head2head.json || true

echo "===== FOLD RESULTS $(date) ====="
$PY python scripts/fold_clean_results.py

echo "ALL CLEAN PROTOCOL DONE $(date)"
