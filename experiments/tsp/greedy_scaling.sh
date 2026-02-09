#!/bin/bash

# Define all checkpoint directories (excluding pomo_n_100 as requested)
checkpoints=(
    "compass_n_500"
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
            slowrl.budget=1 \
            slowrl.checkpointing.restore_path="checkpoints/tsp/${checkpoint}" \
            slowrl.networks.encoder.query_chunk_size=${city_size}  \
            slowrl.networks.encoder.key_chunk_size=${city_size}  \
            slowrl.networks.decoder.query_chunk_size=${city_size}  \
            slowrl.networks.decoder.key_chunk_size=${city_size}  \
            algo_name=${checkpoint}
    done
    
    echo "Completed checkpoint: $checkpoint"
    echo "---"
done

echo "All validations completed!"
