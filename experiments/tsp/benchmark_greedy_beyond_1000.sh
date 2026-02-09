#!/bin/bash

# Accept aux_info as first argument
AUX_INFO=$1

if [ -z "$AUX_INFO" ]; then
    echo "Error: AUX_INFO not provided"
    echo "Usage: ./benchmark_greedy_beyond_1000.sh <aux_info>"
    exit 1
fi

echo "Running benchmark_greedy_beyond_1000 with aux_info=${AUX_INFO}"

# Define all checkpoint directories
checkpoints=(
    "pomo_new"
)

# Define city sizes to test
city_sizes=(1250 1500 2000 2500 3000 4000 5000)

# Loop through each checkpoint
for checkpoint in "${checkpoints[@]}"; do
    echo "Processing checkpoint: $checkpoint"
    
    # Loop through each city size
    for city_size in "${city_sizes[@]}"; do
        echo "  Running validation for ${city_size} cities..."
        
        # Set chunk sizes based on city size
        if [[ $city_size -eq 1250 ]]; then
            chunk_size=1250
        elif [[ $city_size -eq 1500 || $city_size -eq 2500 ]]; then
            chunk_size=500
        else
            chunk_size=1000  # Default for 2000, 3000, 4000, 5000
        fi
        
        python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
            slowrl.environment.num_cities=${city_size} \
            slowrl.problems.num_problems=128 \
            slowrl.batch_size=1 \
            slowrl.validation_pop_size=1 \
            slowrl.rollout.policy.temperature=0 \
            slowrl.budget=1 \
            slowrl.checkpointing.restore_path="checkpoints/tsp/${checkpoint}" \
            slowrl.networks.encoder.query_chunk_size=${chunk_size} \
            slowrl.networks.encoder.key_chunk_size=${chunk_size} \
            slowrl.networks.decoder.query_chunk_size=${chunk_size} \
            slowrl.networks.decoder.key_chunk_size=${chunk_size} \
            slowrl.rollout.aux_info="$AUX_INFO"
    done
    
    echo "Completed checkpoint: $checkpoint"
    echo "---"
done

echo "All validations completed!"