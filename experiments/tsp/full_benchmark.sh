#!/bin/bash

# Accept aux_info as first argument
AUX_INFO=$1

if [ -z "$AUX_INFO" ]; then
    echo "Error: AUX_INFO not provided"
    echo "Usage: ./full_benchmark.sh <aux_info>"
    echo "Example: ./full_benchmark.sh log_dist"
    exit 1
fi

echo "Running full benchmark with aux_info=${AUX_INFO}"

# slowrl and greedy 100, 200, 500, 1000
./experiments/tsp/icam_bench.sh "$AUX_INFO"

./experiments/tsp/icam_bench_greedy.sh "$AUX_INFO"

# 300, 400
./experiments/tsp/benchmark_greedy_300_400.sh "$AUX_INFO"

# 600, 700, 800, 900
./experiments/tsp/benchmark_greedy_600_900.sh "$AUX_INFO"

# 1250 - 5000
./experiments/tsp/benchmark_greedy_beyond_1000.sh "$AUX_INFO"