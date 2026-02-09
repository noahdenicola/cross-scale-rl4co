#!/bin/bash

python3 experiments/train.py --config-name config_exp_tsp.yaml
./experiments/tsp/slowrl_pomo_token.sh
./experiments/tsp/slowrl_pomo_token_greedy.sh


python3 experiments/train.py --config-name config_exp_tsp.yaml token_type="fixed" algo_name="pomo_fixed"
./experiments/tsp/slowrl_pomo_fixed.sh
./experiments/tsp/slowrl_pomo_fixed_greedy.sh

 


