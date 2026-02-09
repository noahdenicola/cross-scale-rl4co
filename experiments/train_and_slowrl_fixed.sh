#!/bin/bash

python3 experiments/train.py --config-name config_exp_tsp.yaml token.type="fixed" algo_name="pomo_fixed_query"
./experiments/tsp/slowrl_pomo_fixed.sh
./experiments/tsp/slowrl_pomo_fixed_greedy.sh


python3 experiments/train.py --config-name config_exp_cvrp.yaml token.type="fixed" algo_name="pomo_fixed_query"
./experiments/cvrp/slowrl_pomo_fixed.sh
./experiments/cvrp/slowrl_pomo_fixed_greedy.sh

 


