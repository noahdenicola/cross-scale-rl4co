#!/bin/bash

# Define all checkpoint directories
checkpoints=(
    "pomo_log_dist"
    "pomo_icam_log_dist"
    "pomo_n_500_log_dist"
    "pomo_n_500_icam_log_dist"
)

# Loop through each checkpoint
for checkpoint in "${checkpoints[@]}"; do
    echo "Processing checkpoint: $checkpoint"
    
    # Experiment 1: same_start_position=True
    echo "  Running Experiment 1 (same_start_position=false)..."
    python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
        slowrl.batch_size=1 \
        slowrl.environment.num_nodes=1000 \
        slowrl.environment.norm_factor=250 \
        slowrl.problems.num_problems=128 \
        slowrl.networks.encoder.query_chunk_size=143 \
        slowrl.networks.encoder.key_chunk_size=143 \
        slowrl.networks.decoder.query_chunk_size=1001 \
        slowrl.networks.decoder.key_chunk_size=1001 \
        slowrl.rollout.aux_info="log_dist" \
        slowrl.checkpointing.restore_path="checkpoints/cvrp/${checkpoint}" \
        algo_name="${checkpoint}"

    # Experiment 2: same_start_position=False
    echo "  Running Experiment 2 (same_start_position=True)..."
    python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
        slowrl.batch_size=1 \
        slowrl.environment.num_nodes=1000 \
        slowrl.environment.norm_factor=250 \
        slowrl.problems.num_problems=128 \
        slowrl.networks.encoder.query_chunk_size=143 \
        slowrl.networks.encoder.key_chunk_size=143 \
        slowrl.networks.decoder.query_chunk_size=1001 \
        slowrl.networks.decoder.key_chunk_size=1001 \
        slowrl.rollout.aux_info="log_dist" \
        slowrl.same_start_position=True \
        slowrl.checkpointing.restore_path="checkpoints/cvrp/${checkpoint}" \
        algo_name="${checkpoint}"

    # Experiment 3: Load validation set with temperature=0
    echo "  Running Experiment 3 (validation set, temperature=0)..."
    python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
        slowrl.batch_size=1 \
        slowrl.environment.num_nodes=1000 \
        slowrl.environment.norm_factor=250 \
        slowrl.problems.load_problem=True \
        slowrl.problems.load_path="data/validation_sets/vrp1000_n128.pkl" \
        slowrl.problems.num_problems=128 \
        slowrl.rollout.policy.temperature=0 \
        slowrl.validation_pop_size=1 \
        slowrl.budget=1 \
        slowrl.networks.encoder.query_chunk_size=143 \
        slowrl.networks.encoder.key_chunk_size=143 \
        slowrl.networks.decoder.query_chunk_size=1001 \
        slowrl.networks.decoder.key_chunk_size=1001 \
        slowrl.rollout.aux_info="log_dist" \
        slowrl.checkpointing.restore_path="checkpoints/cvrp/${checkpoint}" \
        algo_name="${checkpoint}"
    
    echo "Completed checkpoint: $checkpoint"
    echo "---"
done

echo "All validation experiments completed!"