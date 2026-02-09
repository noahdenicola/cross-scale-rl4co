#!/bin/bash

# 1 s.p.
python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml slowrl.num_starting_points=1 slowrl.use_augmentations=True slowrl.budget=200 

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml slowrl.environment.num_nodes=150 slowrl.num_starting_points=1 slowrl.use_augmentations=True slowrl.budget=200 slowrl.environment.norm_factor=60

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml slowrl.environment.num_nodes=200 slowrl.num_starting_points=1 slowrl.use_augmentations=True slowrl.budget=200 slowrl.environment.norm_factor=70

# Full sp
python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml slowrl.use_augmentations=True slowrl.budget=200

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml slowrl.environment.num_nodes=150 slowrl.use_augmentations=True slowrl.budget=200 slowrl.environment.norm_factor=60

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml slowrl.environment.num_nodes=200 slowrl.batch_size=16 slowrl.use_augmentations=True slowrl.budget=200 slowrl.environment.norm_factor=70