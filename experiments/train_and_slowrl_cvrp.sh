#!/bin/bash

python3 experiments/train.py --config-name config_exp_cvrp.yaml 
./experiments/cvrp/icam_bench.sh
./experiments/cvrp/icam_bench_greedy.sh


python3 experiments/train.py --config-name config_exp_cvrp.yaml \
    training_sizes="[100, 500, 25, -1]"
./experiments/cvrp/icam_bench.sh
./experiments/cvrp/icam_bench_greedy.sh






