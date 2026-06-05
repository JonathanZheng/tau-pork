#!/bin/bash
set -e

ROUNDS=100
SEED=0
OUTFILE="results_6slots.txt"
> "$OUTFILE"

echo "Starting 12 parallel tests..."

for slot in {0..5}; do
    python3.12 test_slots.py --our f23 --enemies newer --slot $slot --seed $SEED --rounds $ROUNDS >> "$OUTFILE" 2>&1 &
    python3.12 test_slots.py --our fall --enemies newer --slot $slot --seed $SEED --rounds $ROUNDS >> "$OUTFILE" 2>&1 &
done

wait
echo "All tests finished. Extracting results:"
grep "RES|" "$OUTFILE" | sort
