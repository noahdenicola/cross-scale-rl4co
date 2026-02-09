#!/bin/bash

# Define all checkpoint directories
checkpoints=(
    "pomo_log_dist"
    "pomo_bias"
    "pomo_icam_log_dist"
    "pomo_icam_bias"
)

# Loop through each checkpoint
for checkpoint in "${checkpoints[@]}"; do
    echo "Processing checkpoint: $checkpoint"
    
    # Explicit handling for each checkpoint
    if [ "$checkpoint" = "pomo_log_dist" ] || [ "$checkpoint" = "pomo_icam_log_dist" ]; then
        echo "  Running validation with aux_info=log_dist..."
        
        python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
            slowrl.environment.num_nodes=100 \
            slowrl.environment.norm_factor=50 \
            slowrl.problems.num_problems=10000 \
            slowrl.batch_size=25 \
            slowrl.rollout.aux_info="log_dist" \
            slowrl.checkpointing.restore_path="checkpoints/cvrp/${checkpoint}" \
            algo_name="${checkpoint}"
    else
        echo "  Running validation with default settings..."
        
        python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
            slowrl.environment.num_nodes=100 \
            slowrl.environment.norm_factor=50 \
            slowrl.problems.num_problems=10000 \
            slowrl.batch_size=25 \
            slowrl.checkpointing.restore_path="checkpoints/cvrp/${checkpoint}" \
            algo_name="${checkpoint}"
    fi
    
    # Additional experiment for icam checkpoints
    if [ "$checkpoint" = "pomo_icam_log_dist" ] || [ "$checkpoint" = "pomo_icam_bias" ]; then
        echo "  Running additional 200-node validation..."
        
        if [ "$checkpoint" = "pomo_icam_log_dist" ]; then
            python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
                slowrl.batch_size=8 \
                slowrl.environment.num_nodes=200 \
                slowrl.environment.norm_factor=80 \
                slowrl.problems.load_problem=True \
                slowrl.problems.load_path="data/validation_sets/vrp200_n128.pkl" \
                slowrl.problems.num_problems=128 \
                slowrl.rollout.aux_info="log_dist" \
                slowrl.checkpointing.restore_path="checkpoints/cvrp/${checkpoint}" \
                algo_name="${checkpoint}"
        else
            python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
                slowrl.batch_size=8 \
                slowrl.environment.num_nodes=200 \
                slowrl.environment.norm_factor=80 \
                slowrl.problems.load_problem=True \
                slowrl.problems.load_path="data/validation_sets/vrp200_n128.pkl" \
                slowrl.problems.num_problems=128 \
                slowrl.checkpointing.restore_path="checkpoints/cvrp/${checkpoint}" \
                algo_name="${checkpoint}"
        fi
    fi
    
    echo "Completed checkpoint: $checkpoint"
    echo "---"
done

echo "All validations completed!"