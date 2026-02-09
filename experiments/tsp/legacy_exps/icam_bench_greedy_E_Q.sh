#!/bin/bash

# Slowrl pomo


# 100 sp# 100 sp
python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.environment.num_cities=100 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=25 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.rollout.tokenized.encoder=True \
    slowrl.rollout.tokenized.query=True \
    slowrl.rollout.tokenized.key=False \
    slowrl.rollout.tokenized.value=False \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n_E_Q"


python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.environment.num_cities=200 \
    slowrl.batch_size=16 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp200_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.tokenized.encoder=True \
    slowrl.rollout.tokenized.query=True \
    slowrl.rollout.tokenized.key=False \
    slowrl.rollout.tokenized.value=False \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n_E_Q"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.environment.num_cities=500 \
    slowrl.batch_size=2 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp500_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.tokenized.encoder=True \
    slowrl.rollout.tokenized.query=True \
    slowrl.rollout.tokenized.key=False \
    slowrl.rollout.tokenized.value=False \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n_E_Q"


python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.environment.num_cities=1000 \
    slowrl.problems.num_problems=128 \
    slowrl.batch_size=1 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp1000_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.tokenized.encoder=True \
    slowrl.rollout.tokenized.query=True \
    slowrl.rollout.tokenized.key=False \
    slowrl.rollout.tokenized.value=False \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n_E_Q"

 

