#!/bin/bash

# Array of all checkpoint names
checkpoints=(
    "compass_500"
    "compass_n_500"
)

# Function to run benchmarks for a single checkpoint
run_benchmark() {
    local checkpoint=$1
    echo "============================================="
    echo "Running benchmarks for checkpoint: $checkpoint"
    echo "============================================="
    
    # echo "Running slowrl benchmark (icam_bench.sh)..."
    ./experiments/cvrp/checkpoint/icam_bench.sh "$checkpoint"

    # echo "Running greedy benchmark (icam_bench_greedy.sh)..."
    # ./experiments/cvrp/checkpoint/icam_bench_greedy.sh "$checkpoint"

    # echo "Running greedy beyond 1000 benchmark (icam_bench_greedy_beyond_1000.sh)..."
    # ./experiments/cvrp/checkpoint/icam_bench_greedy_beyond_1000.sh "$checkpoint"
    
    # echo "Completed benchmarks for $checkpoint"
    # echo ""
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