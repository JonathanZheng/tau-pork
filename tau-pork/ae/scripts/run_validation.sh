#!/bin/bash

echo "Starting 150-episode validation test..."
mkdir -p logs/validation

for s in {0..49}; do
    echo "Running Seed $s for Gemini..."
    python3.12 test_ae_local.py --our gemini --enemies new --seed $s --rounds 3 > logs/validation/gemini_seed_$s.txt &
    
    echo "Running Seed $s for New (Baseline)..."
    python3.12 test_ae_local.py --our new --enemies new --seed $s --rounds 3 > logs/validation/new_seed_$s.txt &
    
    # Wait for both conditions of this seed to finish before starting the next seed
    # to avoid completely overloading the CPU.
    wait
    echo "Seed $s completed!"
done

echo "All validation tests complete!"
