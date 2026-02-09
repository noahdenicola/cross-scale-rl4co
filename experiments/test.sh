#!/bin/bash

export NEPTUNE_MODE=offline

# TSP
# CONCAT
python3 experiments/train.py --config-name config_exp_tsp.yaml num_steps=4415550

# NODE
# python3 experiments/train.py --config-name config_exp_tsp.yaml \
#     networks=tsp_tokenized_node \
#     validation.networks=tsp_tokenized_node \
#     num_steps=4415550 \

# # EMBED
# python3 experiments/train.py --config-name config_exp_tsp.yaml \
#     networks=tsp_tokenized_embed \
#     validation.networks=tsp_tokenized_embed \
#     num_steps=4415550 \

# # CVRP
# # CONCAT
python3 experiments/train.py --config-name config_exp_cvrp.yaml num_steps=3093050

# # NODE
# python3 experiments/train.py --config-name config_exp_cvrp.yaml \
#     networks=cvrp_tokenized_node \
#     validation.networks=cvrp_tokenized_node \
#     num_steps=3093050 \

# # EMBED
# python3 experiments/train.py --config-name config_exp_cvrp.yaml \
#     networks=cvrp_tokenized_embed \
#     validation.networks=cvrp_tokenized_embed \
#     num_steps=3093050 \


