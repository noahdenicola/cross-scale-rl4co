#!/bin/bash

# Full sp
python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.problems.load_problem=True slowrl.problems.num_problems=10000 slowrl.batch_size=125 slowrl.rollout.policy.temperature=1

# Temp 0.1
python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.problems.load_problem=True slowrl.problems.num_problems=1000 slowrl.batch_size=25 slowrl.environment.num_cities=125 slowrl.problems.load_path="data/latest_validation_sets/validation/tsp125_test_small_seed1235.pkl"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.problems.load_problem=True slowrl.problems.num_problems=1000 slowrl.batch_size=25 slowrl.environment.num_cities=150 slowrl.problems.load_path="data/latest_validation_sets/validation/tsp150_test_small_seed1235.pkl"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.problems.load_problem=True slowrl.problems.num_problems=1000 slowrl.batch_size=25 slowrl.environment.num_cities=200 slowrl.problems.load_path="data/latest_validation_sets/validation/tsp200_test_small_seed1235.pkl" slowrl.num_cmaes_states=2