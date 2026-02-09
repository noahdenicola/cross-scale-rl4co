#!/bin/bash

# Slowrl COMPASS

# 100 sp
python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.same_start_position=False \
    slowrl.environment.num_cities=100 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.rollout.tokenized.query=false \
    slowrl.rollout.tokenized.key=false \
    slowrl.rollout.tokenized.value=false \
    slowrl.rollout.tokenized.encoder=false \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n" \
  

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.same_start_position=False \
    slowrl.batch_size=32 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.rollout.tokenized.query=false \
    slowrl.rollout.tokenized.key=false \
    slowrl.rollout.tokenized.value=false \
    slowrl.rollout.tokenized.encoder=false \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n" \



python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.same_start_position=False \
    slowrl.batch_size=8 \
    slowrl.environment.num_cities=500 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.rollout.tokenized.query=false \
    slowrl.rollout.tokenized.key=false \
    slowrl.rollout.tokenized.value=false \
    slowrl.rollout.tokenized.encoder=false \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n" \


python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.same_start_position=False \
    slowrl.batch_size=2 \
    slowrl.environment.num_cities=1000 \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.rollout.tokenized.query=false \
    slowrl.rollout.tokenized.key=false \
    slowrl.rollout.tokenized.value=false \
    slowrl.rollout.tokenized.encoder=false \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n" \


#### extras ####

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.same_start_position=False \
#     slowrl.environment.num_cities=150 \
#     slowrl.batch_size=32 \
#     slowrl.rollout.policy.temperature=0 \
#     slowrl.budget=1 \
#     slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n" \
#     slowrl.rollout.tokenized.query=false \
#     slowrl.rollout.tokenized.key=false \
#     slowrl.rollout.tokenized.value=false \
#     slowrl.rollout.tokenized.encoder=false  

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.same_start_position=False \
#     slowrl.batch_size=8 \
#     slowrl.environment.num_cities=250 \
#     slowrl.rollout.policy.temperature=0 \
#     slowrl.budget=1 \
#     slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n" \
#     slowrl.rollout.tokenized.query=false \
#     slowrl.rollout.tokenized.key=false \
#     slowrl.rollout.tokenized.value=false \
#     slowrl.rollout.tokenized.encoder=false

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.same_start_position=False \
#     slowrl.batch_size=8 \
#     slowrl.environment.num_cities=300 \
#     slowrl.rollout.policy.temperature=0 \
#     slowrl.budget=1 \
#     slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n" \
#     slowrl.rollout.tokenized.query=false \
#     slowrl.rollout.tokenized.key=false \
#     slowrl.rollout.tokenized.value=false \
#     slowrl.rollout.tokenized.encoder=false

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.same_start_position=False \
#     slowrl.batch_size=8 \
#     slowrl.environment.num_cities=400 \
#     slowrl.rollout.policy.temperature=0 \
#     slowrl.budget=1 \
#     slowrl.checkpointing.restore_path="checkpoints/tsp/pomo_n" \
#     slowrl.rollout.tokenized.query=false \
#     slowrl.rollout.tokenized.key=false \
#     slowrl.rollout.tokenized.value=false \
#     slowrl.rollout.tokenized.encoder=false



 

