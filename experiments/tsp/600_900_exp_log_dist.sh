#!/bin/bash

# Define all checkpoint directories (excluding pomo_n_100 as requested)
checkpoints=(
    "pomo_log_dist"
    "pomo_icam_log_dist"
    "pomo_n_500_log_dist"
    "pomo_n_500_icam_log_dist"
)

# Define city sizes to test
city_sizes=(600 700 800 900)

# Loop through each checkpoint
for checkpoint in "${checkpoints[@]}"; do
    echo "Processing checkpoint: $checkpoint"
    
    # Loop through each city size
    for city_size in "${city_sizes[@]}"; do
        echo "  Running validation for ${city_size} cities..."
        
        python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
            slowrl.environment.num_cities=${city_size} \
            slowrl.problems.num_problems=1024 \
            slowrl.batch_size=1 \
            slowrl.rollout.policy.temperature=0 \
            slowrl.validation_pop_size=1 \
            slowrl.budget=1 \
            slowrl.checkpointing.restore_path="checkpoints/tsp/${checkpoint}" \
            slowrl.rollout.aux_info="log_dist" \
            algo_name=${checkpoint}
    done
    
    echo "Completed checkpoint: $checkpoint"
    echo "---"
done

echo "All validations completed!"
