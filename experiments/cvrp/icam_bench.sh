#!/bin/bash

# Accept aux_info as first argument
AUX_INFO=$1

if [ -z "$AUX_INFO" ]; then
    echo "Error: AUX_INFO not provided"
    echo "Usage: ./icam_bench.sh <aux_info>"
    exit 1
fi

echo "Running icam_bench with aux_info=${AUX_INFO}"

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.environment.num_nodes=100 \
    slowrl.environment.norm_factor=50 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=25 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=8 \
    slowrl.environment.num_nodes=200 \
    slowrl.environment.norm_factor=70 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/vrp200_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=500 \
    slowrl.environment.norm_factor=130 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/vrp500_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.networks.encoder.query_chunk_size=501 \
    slowrl.networks.encoder.key_chunk_size=501 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=1000 \
    slowrl.environment.norm_factor=230 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/vrp1000_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.networks.encoder.query_chunk_size=143 \
    slowrl.networks.encoder.key_chunk_size=143 \
    slowrl.networks.decoder.query_chunk_size=1001 \
    slowrl.networks.decoder.key_chunk_size=1001 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n"

#### TEMP 1 ####

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.environment.num_nodes=100 \
    slowrl.environment.norm_factor=50 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=25 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=8 \
    slowrl.environment.num_nodes=200 \
    slowrl.environment.norm_factor=70 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/vrp200_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n"