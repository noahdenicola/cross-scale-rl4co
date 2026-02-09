#!/bin/bash

# Accept aux_info as first argument
AUX_INFO=$1

if [ -z "$AUX_INFO" ]; then
    echo "Error: AUX_INFO not provided"
    echo "Usage: ./icam_bench_greedy_beyond_1000.sh <aux_info>"
    exit 1
fi

echo "Running icam_bench_greedy_beyond_1000 with aux_info=${AUX_INFO}"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=1250 \
    slowrl.environment.norm_factor=280 \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.validation_pop_size=1 \
    slowrl.budget=1 \
    slowrl.networks.encoder.query_chunk_size=139 \
    slowrl.networks.encoder.key_chunk_size=139 \
    slowrl.networks.decoder.query_chunk_size=1251 \
    slowrl.networks.decoder.key_chunk_size=1251 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_500_${AUX_INFO}" \
    algo_name="pomo_500_${AUX_INFO}"

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=1500 \
    slowrl.environment.norm_factor=330 \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.validation_pop_size=1 \
    slowrl.budget=1 \
    slowrl.networks.encoder.query_chunk_size=79 \
    slowrl.networks.encoder.key_chunk_size=79 \
    slowrl.networks.decoder.query_chunk_size=1501 \
    slowrl.networks.decoder.key_chunk_size=1501 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_500_${AUX_INFO}" \
    algo_name="pomo_500_${AUX_INFO}"

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=2000 \
    slowrl.environment.norm_factor=430 \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.validation_pop_size=1 \
    slowrl.budget=1 \
    slowrl.networks.encoder.query_chunk_size=87 \
    slowrl.networks.encoder.key_chunk_size=87 \
    slowrl.networks.decoder.query_chunk_size=2001 \
    slowrl.networks.decoder.key_chunk_size=2001 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_500_${AUX_INFO}" \
    algo_name="pomo_500_${AUX_INFO}"

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=2500 \
    slowrl.environment.norm_factor=530 \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.validation_pop_size=1 \
    slowrl.budget=1 \
    slowrl.networks.encoder.query_chunk_size=61 \
    slowrl.networks.encoder.key_chunk_size=61 \
    slowrl.networks.decoder.query_chunk_size=2501 \
    slowrl.networks.decoder.key_chunk_size=2501 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_500_${AUX_INFO}" \
    algo_name="pomo_500_${AUX_INFO}"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=3000 \
    slowrl.environment.norm_factor=630 \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.validation_pop_size=1 \
    slowrl.budget=1 \
    slowrl.networks.encoder.query_chunk_size=3001\
    slowrl.networks.encoder.key_chunk_size=3001 \
    slowrl.networks.decoder.query_chunk_size=3001 \
    slowrl.networks.decoder.key_chunk_size=3001 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_500_${AUX_INFO}" \
    algo_name="pomo_500_${AUX_INFO}"



python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=4000 \
    slowrl.environment.norm_factor=830 \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.validation_pop_size=1 \
    slowrl.budget=1 \
    slowrl.networks.encoder.query_chunk_size=4001\
    slowrl.networks.encoder.key_chunk_size=4001 \
    slowrl.networks.decoder.query_chunk_size=4001 \
    slowrl.networks.decoder.key_chunk_size=4001 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_500_${AUX_INFO}" \
    algo_name="pomo_500_${AUX_INFO}"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=5000 \
    slowrl.environment.norm_factor=1030 \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.validation_pop_size=1 \
    slowrl.budget=1 \
    slowrl.networks.encoder.query_chunk_size=1667\
    slowrl.networks.encoder.key_chunk_size=1667 \
    slowrl.networks.decoder.query_chunk_size=5001 \
    slowrl.networks.decoder.key_chunk_size=5001 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_500_${AUX_INFO}" \
    algo_name="pomo_500_${AUX_INFO}"