#!/bin/bash

# Accept aux_info as first argument
AUX_INFO=$1

if [ -z "$AUX_INFO" ]; then
    echo "Error: AUX_INFO not provided"
    echo "Usage: ./benchmark_greedy_600_900.sh <aux_info>"
    exit 1
fi

echo "Running benchmark_greedy_600_900 with aux_info=${AUX_INFO}"

# Define all checkpoint directories (excluding pomo_n_100 as requested)
checkpoints=(
    "pomo_new"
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
            slowrl.rollout.aux_info="$AUX_INFO"
    done
    
    echo "Completed checkpoint: $checkpoint"
    echo "---"
done

echo "All validations completed!"
