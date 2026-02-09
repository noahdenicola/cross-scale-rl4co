#!/bin/bash

python3 experiments/train.py --config-name config_cvrp_tsp.yaml \
    training_sizes="[100, 500, 25, -1]"

./experiments/cvrp/icam_bench.sh
./experiments/cvrp/icam_bench_fsp.sh
./experiments/cvrp/icam_bench_greedy.sh







