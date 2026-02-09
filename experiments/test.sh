#!/bin/bash

export NEPTUNE_MODE=offline

python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.num_chunks=4 \
    slowrl.environment.num_nodes=1000 \
    slowrl.environment.norm_factor=250 \
    slowrl.problems.num_problems=128 \
    slowrl.networks.encoder.query_chunk_size=143 \
    slowrl.networks.encoder.key_chunk_size=143 \
    slowrl.networks.decoder.query_chunk_size=1001 \
    slowrl.networks.decoder.key_chunk_size=1001 \
    slowrl.rollout.policy.temperature=1 \
    slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_final"

