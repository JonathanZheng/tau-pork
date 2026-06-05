#!/usr/bin/env bash
# capture_dataset.sh — drive multiple opponent/seed configs through
# test_ae_local.py with the observe-only decision logger enabled, accumulating
# every decision into a single JSONL, then run the analyzer.
#
# Only our slot-0 bot (ae_manager.py / "new") is instrumented, so we capture
# against enemies that do NOT log (old, random) to keep the dataset cleanly
# attributable to our agent.
#
# Usage:
#   scripts/capture_dataset.sh                 # default config matrix
#   ROUNDS=10 SEEDS="0 100 200" scripts/capture_dataset.sh
#   ENEMIES="old random" NOVICE=1 scripts/capture_dataset.sh
#
# Env knobs:
#   ROUNDS  episodes per (enemy,seed) config        (default 10)
#   SEEDS   space-separated base seeds              (default "0 1000 2000")
#   ENEMIES space-separated enemy kinds: old|random (default "old random")
#   NOVICE  set to 1 to force novice map            (default unset)
#   OUT     decision JSONL path                     (default logs/decisions.jsonl)
#   CSV     dataset CSV path                        (default logs/decisions_dataset.csv)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=python3.12
ROUNDS="${ROUNDS:-10}"
SEEDS="${SEEDS:-0 1000 2000}"
ENEMIES="${ENEMIES:-old random}"
OUT="${OUT:-logs/decisions.jsonl}"
CSV="${CSV:-logs/decisions_dataset.csv}"
NOVICE_FLAG=""
[ "${NOVICE:-0}" = "1" ] && NOVICE_FLAG="--novice"

mkdir -p "$(dirname "$OUT")"
echo "Fresh capture -> $OUT  (rounds=$ROUNDS  seeds=[$SEEDS]  enemies=[$ENEMIES]  novice=${NOVICE:-0})"
rm -f "$OUT"

n=0
for enemy in $ENEMIES; do
  for seed in $SEEDS; do
    n=$((n + 1))
    echo "=== [$n] enemies=$enemy seed=$seed rounds=$ROUNDS ==="
    AE_INSTRUMENT=1 AE_INSTRUMENT_PATH="$OUT" \
      "$PY" test_ae_local.py --our new --enemies "$enemy" --seed "$seed" \
            --rounds "$ROUNDS" $NOVICE_FLAG 2>&1 | grep -E "our agent|enemies " || true
  done
done

echo
echo "Captured $(wc -l < "$OUT") decision records across $n configs."
echo "=== analysis ==="
"$PY" -m scripts.analyze_decisions --log "$OUT" --csv "$CSV"
