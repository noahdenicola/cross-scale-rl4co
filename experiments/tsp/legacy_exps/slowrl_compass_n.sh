#!/bin/bash

# Slowrl COMPASS

# 100 sp
python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.environment.num_cities=100 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=125 \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n"


python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=16 \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=2 \
    slowrl.environment.num_cities=500 \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n"


python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_cities=1000 \
    slowrl.problems.num_problems=128 \
    # slowrl.checkpointing.restore_path="checkpoints/tsp/compass_n"







 

