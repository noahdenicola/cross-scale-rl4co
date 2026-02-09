#!/bin/bash

# 100 sp
python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.environment.num_nodes=100 \
    slowrl.environment.norm_factor=50 \
    slowrl.rollout.policy.temperature=1 \
    algo_name="compass" slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_final"

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=16 \
    slowrl.rollout.policy.temperature=1 \
    algo_name="compass" slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_final"

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=4 \
    slowrl.environment.num_nodes=500 \
    slowrl.environment.norm_factor=130 \
    slowrl.networks.encoder.query_chunk_size=501 \
    slowrl.networks.encoder.key_chunk_size=501 \
    algo_name="compass" slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_final"

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=2 \
    slowrl.environment.num_nodes=1000 \
    slowrl.environment.norm_factor=230 \
    slowrl.networks.encoder.query_chunk_size=143 \
    slowrl.networks.encoder.key_chunk_size=143 \
    slowrl.networks.decoder.query_chunk_size=1001 \
    slowrl.networks.decoder.key_chunk_size=1001 \
    algo_name="compass" slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_final"

# 100 sp
python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.same_start_position=False \
    slowrl.environment.num_nodes=100 \
    slowrl.environment.norm_factor=50 \
    slowrl.rollout.policy.temperature=1 \
    algo_name="compass" slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_final"

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.same_start_position=False \
    slowrl.batch_size=16 \
    slowrl.rollout.policy.temperature=1 \
    algo_name="compass" slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_final"

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.same_start_position=False \
    slowrl.batch_size=4 \
    slowrl.environment.num_nodes=500 \
    slowrl.environment.norm_factor=130 \
    slowrl.networks.encoder.query_chunk_size=501 \
    slowrl.networks.encoder.key_chunk_size=501 \
    algo_name="compass" slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_final"\

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.same_start_position=False \
    slowrl.batch_size=2 \
    slowrl.environment.num_nodes=1000 \
    slowrl.environment.norm_factor=230 \
    slowrl.networks.encoder.query_chunk_size=143 \
    slowrl.networks.encoder.key_chunk_size=143 \
    slowrl.networks.decoder.query_chunk_size=1001 \
    slowrl.networks.decoder.key_chunk_size=1001 \
    algo_name="compass" slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_final"
 
 

