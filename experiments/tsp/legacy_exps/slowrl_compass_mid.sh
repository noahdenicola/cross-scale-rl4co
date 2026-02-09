#!/bin/bash

# Slowrl COMPASS

# 100 sp
# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.environment.num_cities=100 slowrl.rollout.policy.temperature=1 slowrl.num_cmaes_states=3
python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.batch_size=32 slowrl.rollout.policy.temperature=1
# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.batch_size=8 slowrl.environment.num_cities=500
# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.batch_size=2 slowrl.environment.num_cities=1000 slowrl.problems.num_problems=128

# 100 sp
# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.same_start_position=False slowrl.environment.num_cities=100 slowrl.rollout.policy.temperature=1 slowrl.num_cmaes_states=3
python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.same_start_position=False slowrl.batch_size=32 slowrl.rollout.policy.temperature=1
# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.same_start_position=False slowrl.batch_size=8 slowrl.environment.num_cities=500
# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.same_start_position=False slowrl.batch_size=2 slowrl.environment.num_cities=1000 slowrl.problems.num_problems=128




 

