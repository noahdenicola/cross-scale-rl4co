#!/bin/bash

# Define checkpoint directories
checkpoints=(
    "pomo_bias"
    "pomo_icam_bias"
    "pomo_n_500_bias"
    "pomo_n_500_icam_bias"
)

# Loop through each checkpoint
for checkpoint in "${checkpoints[@]}"; do
    echo "Processing checkpoint: $checkpoint"
    
    python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
        slowrl.environment.num_cities=300 \
        slowrl.problems.num_problems=1024 \
        slowrl.batch_size=8 \
        slowrl.rollout.aux_info="bias" \
        slowrl.rollout.policy.temperature=0 \
        slowrl.validation_pop_size=1 \
        slowrl.budget=1 \
        slowrl.checkpointing.restore_path="checkpoints/tsp/${checkpoint}" \
        algo_name=${checkpoint}
    
    python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
        slowrl.environment.num_cities=400 \
        slowrl.problems.num_problems=1024 \
        slowrl.batch_size=8 \
        slowrl.rollout.aux_info="bias" \
        slowrl.rollout.policy.temperature=0 \
        slowrl.validation_pop_size=1 \
        slowrl.budget=1 \
        slowrl.checkpointing.restore_path="checkpoints/tsp/${checkpoint}" \
        algo_name=${checkpoint}
    
    echo "Completed checkpoint: $checkpoint"
    echo "---"
done

echo "All validations completed!"