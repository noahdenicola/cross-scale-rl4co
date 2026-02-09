#!/bin/bash

# # TSP
# # log_dist 500
# # bias 500
# python3 experiments/train.py --config-name config_exp_tsp.yaml \
#     rollout.aux_info="log_dist" \
#     algo_name="pomo_500_log_dist"

# ./experiments/tsp/full_benchmark.sh "log_dist"


# python3 experiments/train.py --config-name config_exp_tsp.yaml \
#     rollout.aux_info="bias" \
#     algo_name="pomo_500_bias"

# ./experiments/tsp/full_benchmark.sh "bias"


# # CVRP
# # log_dist 500
# # bias 500
# python3 experiments/train.py --config-name config_exp_cvrp.yaml \
#     rollout.aux_info="log_dist" \
#     algo_name="pomo_500_log_dist"

# ./experiments/cvrp/full_benchmark.sh "log_dist"


# python3 experiments/train.py --config-name config_exp_cvrp.yaml \
#     rollout.aux_info="bias" \
#     algo_name="pomo_500_bias"

# ./experiments/cvrp/full_benchmark.sh "bias"


./experiments/cvrp/icam_bench_greedy_beyond_1000.sh "log_dist"

./experiments/cvrp/icam_bench_greedy_beyond_1000.sh "bias"