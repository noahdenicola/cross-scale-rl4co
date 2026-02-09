#!/bin/bash

# Check if checkpoint name is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <checkpoint_name>"
    echo "Example: $0 pomo_n"
    exit 1
fi

CHECKPOINT_NAME=$1


python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
    eas.batch_size=1 \
    eas.environment.num_nodes=1250 \
    eas.environment.norm_factor=280 \
    eas.problems.num_problems=128 \
    eas.rollout.policy.temperature=0 \
    eas.validation_pop_size=1 \
    eas.budget=1 \
    eas.networks.encoder.query_chunk_size=139 \
    eas.networks.encoder.key_chunk_size=139 \
    eas.networks.decoder.query_chunk_size=1251 \
    eas.networks.decoder.key_chunk_size=1251 \
    eas.checkpointing.restore_path="${CHECKPOINT_NAME}" \
    algo_name="EAS-${CHECKPOINT_NAME}"


python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
    eas.batch_size=1 \
    eas.environment.num_nodes=1500 \
    eas.environment.norm_factor=330 \
    eas.problems.num_problems=128 \
    eas.rollout.policy.temperature=0 \
    eas.validation_pop_size=1 \
    eas.budget=1 \
    eas.networks.encoder.query_chunk_size=79 \
    eas.networks.encoder.key_chunk_size=79 \
    eas.networks.decoder.query_chunk_size=1501 \
    eas.networks.decoder.key_chunk_size=1501 \
    eas.checkpointing.restore_path="${CHECKPOINT_NAME}" \
    algo_name="EAS-${CHECKPOINT_NAME}"

python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
    eas.batch_size=1 \
    eas.environment.num_nodes=2000 \
    eas.environment.norm_factor=430 \
    eas.problems.num_problems=128 \
    eas.rollout.policy.temperature=0 \
    eas.validation_pop_size=1 \
    eas.budget=1 \
    eas.networks.encoder.query_chunk_size=87 \
    eas.networks.encoder.key_chunk_size=87 \
    eas.networks.decoder.query_chunk_size=2001 \
    eas.networks.decoder.key_chunk_size=2001 \
    eas.checkpointing.restore_path="${CHECKPOINT_NAME}" \
    algo_name="EAS-${CHECKPOINT_NAME}"

python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
    eas.batch_size=1 \
    eas.environment.num_nodes=2500 \
    eas.environment.norm_factor=530 \
    eas.problems.num_problems=128 \
    eas.rollout.policy.temperature=0 \
    eas.validation_pop_size=1 \
    eas.budget=1 \
    eas.networks.encoder.query_chunk_size=61 \
    eas.networks.encoder.key_chunk_size=61 \
    eas.networks.decoder.query_chunk_size=2501 \
    eas.networks.decoder.key_chunk_size=2501 \
    eas.checkpointing.restore_path="${CHECKPOINT_NAME}" \
    algo_name="EAS-${CHECKPOINT_NAME}"


python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
    eas.batch_size=1 \
    eas.environment.num_nodes=3000 \
    eas.environment.norm_factor=630 \
    eas.problems.num_problems=128 \
    eas.rollout.policy.temperature=0 \
    eas.validation_pop_size=1 \
    eas.budget=1 \
    eas.networks.encoder.query_chunk_size=3001\
    eas.networks.encoder.key_chunk_size=3001 \
    eas.networks.decoder.query_chunk_size=3001 \
    eas.networks.decoder.key_chunk_size=3001 \
    eas.checkpointing.restore_path="${CHECKPOINT_NAME}" \
    algo_name="EAS-${CHECKPOINT_NAME}"



python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
    eas.batch_size=1 \
    eas.environment.num_nodes=4000 \
    eas.environment.norm_factor=830 \
    eas.problems.num_problems=128 \
    eas.rollout.policy.temperature=0 \
    eas.validation_pop_size=1 \
    eas.budget=1 \
    eas.networks.encoder.query_chunk_size=4001\
    eas.networks.encoder.key_chunk_size=4001 \
    eas.networks.decoder.query_chunk_size=4001 \
    eas.networks.decoder.key_chunk_size=4001 \
    eas.checkpointing.restore_path="${CHECKPOINT_NAME}" \
    algo_name="EAS-${CHECKPOINT_NAME}"


python3 experiments/eas.py --config-name config_exp_cvrp.yaml \
    eas.batch_size=1 \
    eas.environment.num_nodes=5000 \
    eas.environment.norm_factor=1030 \
    eas.problems.num_problems=128 \
    eas.rollout.policy.temperature=0 \
    eas.validation_pop_size=1 \
    eas.budget=1 \
    eas.networks.encoder.query_chunk_size=1667\
    eas.networks.encoder.key_chunk_size=1667 \
    eas.networks.decoder.query_chunk_size=5001 \
    eas.networks.decoder.key_chunk_size=5001 \
    eas.checkpointing.restore_path="${CHECKPOINT_NAME}" \
    algo_name="EAS-${CHECKPOINT_NAME}"