#!/bin/bash

# Accept aux_info as first argument
AUX_INFO=$1

if [ -z "$AUX_INFO" ]; then
    echo "Error: AUX_INFO not provided"
    echo "Usage: ./benchmark_greedy_300_400.sh <aux_info>"
    exit 1
fi

echo "Running benchmark_greedy_300_400 with aux_info=${AUX_INFO}"

# Define checkpoint directories
checkpoints=(
    "pomo_new"
)

# Loop through each checkpoint
for checkpoint in "${checkpoints[@]}"; do
    echo "Processing checkpoint: $checkpoint"
    
    python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
        slowrl.environment.num_cities=300 \
        slowrl.problems.num_problems=1024 \
        slowrl.batch_size=8 \
        slowrl.rollout.policy.temperature=0 \
        slowrl.validation_pop_size=1 \
        slowrl.budget=1 \
        slowrl.checkpointing.restore_path="checkpoints/tsp/${checkpoint}" \
        slowrl.rollout.aux_info="$AUX_INFO"
    
    python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
        slowrl.environment.num_cities=400 \
        slowrl.problems.num_problems=1024 \
        slowrl.batch_size=8 \
        slowrl.rollout.policy.temperature=0 \
        slowrl.validation_pop_size=1 \
        slowrl.budget=1 \
        slowrl.checkpointing.restore_path="checkpoints/tsp/${checkpoint}" \
        slowrl.rollout.aux_info="$AUX_INFO"
    
    echo "Completed checkpoint: $checkpoint"
    echo "---"
done

echo "All validations completed!"