#!/bin/bash

# Check if checkpoint name is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <checkpoint_name>"
    echo "Example: $0 pomo_n"
    exit 1
fi

CHECKPOINT_NAME=$1

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.environment.num_nodes=100 \
    slowrl.environment.norm_factor=50 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=25 \
    slowrl.same_start_position=True \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=8 \
    slowrl.environment.num_nodes=200 \
    slowrl.environment.norm_factor=70 \
    slowrl.same_start_position=True \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=500 \
    slowrl.environment.norm_factor=130 \
    slowrl.networks.encoder.query_chunk_size=501 \
    slowrl.networks.encoder.key_chunk_size=501 \
    slowrl.same_start_position=True \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=1000 \
    slowrl.environment.norm_factor=230 \
    slowrl.problems.num_problems=128 \
    slowrl.networks.encoder.query_chunk_size=143 \
    slowrl.networks.encoder.key_chunk_size=143 \
    slowrl.networks.decoder.query_chunk_size=1001 \
    slowrl.networks.decoder.key_chunk_size=1001 \
    slowrl.same_start_position=True \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}"


##### Temp 1 #####
python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.environment.num_nodes=100 \
    slowrl.environment.norm_factor=50 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=25 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.same_start_position=True \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=8 \
    slowrl.environment.num_nodes=200 \
    slowrl.environment.norm_factor=70 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.same_start_position=True \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=500 \
    slowrl.environment.norm_factor=130 \
    slowrl.networks.encoder.query_chunk_size=501 \
    slowrl.networks.encoder.key_chunk_size=501 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.same_start_position=True \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}"