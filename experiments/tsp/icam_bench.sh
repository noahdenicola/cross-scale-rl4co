#!/bin/bash

# Check if checkpoint name is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <checkpoint_name>"
    echo "Example: $0 pomo_n"
    exit 1
fi

CHECKPOINT_NAME=$1

# python3 experiments/eas.py --config-name config_exp_tsp.yaml \
#     eas.environment.num_cities=100 \
#     eas.problems.num_problems=10000 \
#     eas.batch_size=10 \
#     eas.checkpointing.restore_path="checkpoints/tsp/${CHECKPOINT_NAME}" \
#     algo_name="EAS-${CHECKPOINT_NAME}"


# python3 experiments/eas.py --config-name config_exp_tsp.yaml \
#     eas.batch_size=8 \
#     eas.environment.num_cities=200 \
#     eas.problems.load_problem=True \
#     eas.problems.load_path="data/validation_sets/TSP200_n128.pkl" \
#     eas.problems.num_problems=128 \
#     eas.checkpointing.restore_path="checkpoints/tsp/${CHECKPOINT_NAME}" \
#     algo_name="EAS-${CHECKPOINT_NAME}"

# python3 experiments/eas.py --config-name config_exp_tsp.yaml \
#     eas.batch_size=1 \
#     eas.environment.num_cities=500 \
#     eas.problems.load_problem=True \
#     eas.problems.load_path="data/validation_sets/TSP500_n128.pkl" \
#     eas.problems.num_problems=128 \
#     eas.checkpointing.restore_path="checkpoints/tsp/${CHECKPOINT_NAME}" \
#     algo_name="EAS-${CHECKPOINT_NAME}"

python3 experiments/eas.py --config-name config_exp_tsp.yaml \
    eas.batch_size=1 \
    eas.environment.num_cities=1000 \
    eas.problems.load_problem=True \
    eas.problems.load_path="data/validation_sets/TSP1000_n128.pkl" \
    eas.problems.num_problems=128 \
    eas.checkpointing.restore_path="checkpoints/tsp/${CHECKPOINT_NAME}" \
    algo_name="EAS-${CHECKPOINT_NAME}"







 