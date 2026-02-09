#!/bin/bash

# Array of all checkpoint names
checkpoints=(
    "pomo_500"
    "pomo_n_500"
    "pomo_100"
)

# Function to run benchmarks for a single checkpoint
run_benchmark() {
    local checkpoint=$1
    echo "============================================="
    echo "Running benchmarks for checkpoint: $checkpoint"
    echo "============================================="
    
    echo "Running slowrl benchmark (icam_bench.sh)..."
    ./experiments/cvrp/icam_bench_1000.sh "$checkpoint"

    echo "Completed benchmarks for $checkpoint"
    echo ""
}

# Main execution
echo "Starting benchmark runs for all checkpoints..."
echo "Total checkpoints to process: ${#checkpoints[@]}"
echo ""

for checkpoint in "${checkpoints[@]}"; do
    run_benchmark "$checkpoint"
done

echo "============================================="
echo "All benchmarks completed!"
echo "============================================="