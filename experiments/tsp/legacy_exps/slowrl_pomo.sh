#!/bin/bash

# Slowrl pomo

# 100 sp
# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.environment.num_cities=100 \
#     slowrl.rollout.policy.temperature=1 \
#     algo_name="pomo" slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.batch_size=32 \
#     slowrl.rollout.policy.temperature=1 \
#     algo_name="pomo" slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo" 

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.batch_size=8 \
#     slowrl.environment.num_cities=500 \
#     algo_name="pomo" slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.batch_size=2 \
#     slowrl.environment.num_cities=1000 \
#     slowrl.problems.num_problems=128 \
#     algo_name="pomo" slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

# # 100 sp
python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.same_start_position=False \
    slowrl.environment.num_cities=100 \
    slowrl.rollout.policy.temperature=1 \
    algo_name="pomo" slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.same_start_position=False \
    slowrl.batch_size=32 \
    slowrl.rollout.policy.temperature=1 \
    algo_name="pomo" slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.same_start_position=False \
    slowrl.batch_size=8 \
    slowrl.environment.num_cities=500 \
    algo_name="pomo" slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.same_start_position=False \
    slowrl.batch_size=2 \
    slowrl.environment.num_cities=1000 \
    slowrl.problems.num_problems=128 \
    algo_name="pomo" slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"


 

