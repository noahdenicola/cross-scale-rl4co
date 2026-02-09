#!/bin/bash

# Check if checkpoint name is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <checkpoint_name>"
    echo "Example: $0 pomo_n"
    exit 1
fi

CHECKPOINT_NAME=$1

# python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
#     eas.environment.num_nodes=100 \
#     eas.environment.norm_factor=50 \
#     eas.problems.num_problems=10000 \
#     eas.batch_size=10 \
#     eas.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}" \
#     algo_name="EAS-${CHECKPOINT_NAME}"


# python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
#     eas.batch_size=4 \
#     eas.environment.num_nodes=200 \
#     eas.environment.norm_factor=70 \
#     eas.problems.load_problem=True \
#     eas.problems.load_path="data/validation_sets/vrp200_n128.pkl" \
#     eas.problems.num_problems=128 \
#     eas.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}" \
#     algo_name="EAS-${CHECKPOINT_NAME}"


# python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
#     eas.batch_size=1 \
#     eas.environment.num_nodes=500 \
#     eas.environment.norm_factor=130 \
#     eas.problems.load_problem=True \
#     eas.problems.load_path="data/validation_sets/vrp500_n128.pkl" \
#     eas.problems.num_problems=128 \
#     eas.networks.encoder.query_chunk_size=501 \
#     eas.networks.encoder.key_chunk_size=501 \
#     eas.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}" \
#     algo_name="EAS-${CHECKPOINT_NAME}"


python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
    eas.batch_size=1 \
    eas.environment.num_nodes=1000 \
    eas.environment.norm_factor=230 \
    eas.num_starting_points=500 \
    eas.problems.load_problem=True \
    eas.problems.load_path="data/validation_sets/vrp1000_n128.pkl" \
    eas.problems.num_problems=128 \
    eas.networks.encoder.query_chunk_size=143 \
    eas.networks.encoder.key_chunk_size=143 \
    eas.networks.decoder.query_chunk_size=143 \
    eas.networks.decoder.key_chunk_size=143 \
    eas.checkpointing.restore_path="checkpoints/cvrp/${CHECKPOINT_NAME}" \
    algo_name="EAS-${CHECKPOINT_NAME}"
