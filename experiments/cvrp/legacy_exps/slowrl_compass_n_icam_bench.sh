#!/bin/bash

# 100 sp
#!/bin/bash

# #100 sp
python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.environment.num_nodes=100 \
    slowrl.environment.norm_factor=50 \
    slowrl.problems.num_problems=10000 \
    slowrl.batch_size=25 \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_n"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=8 \
    slowrl.environment.norm_factor=80 \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_n"


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=500 \
    slowrl.environment.norm_factor=100 \
    slowrl.networks.encoder.query_chunk_size=501 \
    slowrl.networks.encoder.key_chunk_size=501 \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_n"



python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=1 \
    slowrl.environment.num_nodes=1000 \
    slowrl.environment.norm_factor=250 \
    slowrl.problems.num_problems=128 \
    slowrl.num_starting_points=800 \
    slowrl.budget=1920 \
    slowrl.networks.encoder.query_chunk_size=143 \
    slowrl.networks.encoder.key_chunk_size=143 \
    slowrl.networks.decoder.query_chunk_size=1001 \
    slowrl.networks.decoder.key_chunk_size=1001 \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/compass_n"

