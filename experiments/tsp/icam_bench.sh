#!/bin/bash

# Slowrl pomo

# Accept aux_info as first argument
AUX_INFO=$1

if [ -z "$AUX_INFO" ]; then
    echo "Error: AUX_INFO not provided"
    echo "Usage: ./icam_bench.sh <aux_info>"
    exit 1
fi

echo "Running icam_bench with aux_info=${AUX_INFO}"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.environment.num_cities=100 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=25 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=16 \
    slowrl.environment.num_cities=200 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp200_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=16 \
    slowrl.environment.num_cities=200 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp200_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=2 \
    slowrl.environment.num_cities=500 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp500_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_cities=1000 \
    slowrl.problems.load_problem=True \
    slowrl.problems.load_path="data/validation_sets/tsp1000_n128.pkl" \
    slowrl.problems.num_problems=128 \
    slowrl.rollout.aux_info="$AUX_INFO" \
    # slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"


##### temp 1 ####
# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.environment.num_cities=100 \
#     slowrl.problems.num_problems=10000 \
#     slowrl.batch_size=25 \
#     slowrl.rollout.policy.temperature=1 \
#     slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.batch_size=16 \
#     slowrl.environment.num_cities=200 \
#     slowrl.rollout.policy.temperature=1 \
#     slowrl.problems.load_problem=True \
#     slowrl.problems.load_path="data/validation_sets/tsp200_n128.pkl" \
#     slowrl.problems.num_problems=128 \
#     slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.batch_size=2 \
#     slowrl.environment.num_cities=500 \
#     slowrl.rollout.policy.temperature=1 \
#     slowrl.problems.load_problem=True \
#     slowrl.problems.load_path="data/validation_sets/tsp500_n128.pkl" \
#     slowrl.problems.num_problems=128 \
#     slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml \
#     slowrl.batch_size=1 \
#     slowrl.environment.num_cities=1000 \
#     slowrl.problems.num_problems=128 \
#     slowrl.rollout.policy.temperature=1 \
#     slowrl.problems.load_problem=True \
#     slowrl.problems.load_path="data/validation_sets/tsp1000_n128.pkl" \
#     slowrl.problems.num_problems=128 \
#     slowrl.checkpointing.restore_path="data/checkpoints/tsp/pomo"





 

