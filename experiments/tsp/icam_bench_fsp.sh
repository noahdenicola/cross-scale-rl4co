#!/bin/bash

# Slowrl pomo

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.environment.num_cities=100 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=25 \
    slowrl.num_cmaes_states=3 \
    slowrl.same_start_position=True \
    slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n_500_less_steps"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=16 \
    slowrl.environment.num_cities=200 \
    slowrl.same_start_position=True \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp200_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n_500_less_steps"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=2 \
    slowrl.environment.num_cities=500 \
    slowrl.same_start_position=True \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp500_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n_500_less_steps"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_cities=1000 \
    slowrl.problems.num_problems=128 \
    slowrl.same_start_position=True \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp1000_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n_500_less_steps"


##### temp 1 ####
python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.environment.num_cities=100 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=25 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.same_start_position=True \
    slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n_500_less_steps"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=16 \
    slowrl.environment.num_cities=200 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.same_start_position=True \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp200_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n_500_less_steps"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=2 \
    slowrl.environment.num_cities=500 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.same_start_position=True \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp500_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n_500_less_steps"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_cities=1000 \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.same_start_position=True \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp1000_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n_500_less_steps"





 