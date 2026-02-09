#!/bin/bash

# 100 sp
#!/bin/bash

# #100 sp
python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.environment.num_nodes=100 \
    slowrl.environment.norm_factor=50 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.rollout.tokenized.query=false \
    slowrl.rollout.tokenized.key=false \
    slowrl.rollout.tokenized.value=false \
    slowrl.rollout.tokenized.encoder=false \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n" \


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=16 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.rollout.tokenized.query=false \
    slowrl.rollout.tokenized.key=false \
    slowrl.rollout.tokenized.value=false \
    slowrl.rollout.tokenized.encoder=false \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n" \


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=4 \
    slowrl.environment.num_nodes=500 \
    slowrl.environment.norm_factor=130 \
    slowrl.networks.encoder.query_chunk_size=501 \
    slowrl.networks.encoder.key_chunk_size=501 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.rollout.tokenized.query=false \
    slowrl.rollout.tokenized.key=false \
    slowrl.rollout.tokenized.value=false \
    slowrl.rollout.tokenized.encoder=false \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n" \


python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
    slowrl.batch_size=2 \
    slowrl.environment.num_nodes=1000 \
    slowrl.environment.norm_factor=230 \
    slowrl.problems.num_problems=128 \
    slowrl.networks.encoder.query_chunk_size=143 \
    slowrl.networks.encoder.key_chunk_size=143 \
    slowrl.networks.decoder.query_chunk_size=1001 \
    slowrl.networks.decoder.key_chunk_size=1001 \
    slowrl.rollout.policy.temperature=0 \
    slowrl.budget=1 \
    slowrl.rollout.tokenized.query=false \
    slowrl.rollout.tokenized.key=false \
    slowrl.rollout.tokenized.value=false \
    slowrl.rollout.tokenized.encoder=false \
    # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n" \


#### extras ####

# python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
#     slowrl.batch_size=16 \
#     slowrl.environment.num_nodes=150 \
#     slowrl.environment.norm_factor=60 \
#     slowrl.rollout.policy.temperature=0 \
#     slowrl.budget=1 \
#     slowrl.rollout.tokenized.query=false \
#     slowrl.rollout.tokenized.key=false \
#     slowrl.rollout.tokenized.value=false \
#     slowrl.rollout.tokenized.encoder=false \
#     # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n" \

# python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
#     slowrl.batch_size=4 \
#     slowrl.environment.num_nodes=250 \
#     slowrl.environment.norm_factor=80 \
#     slowrl.networks.encoder.query_chunk_size=501 \
#     slowrl.networks.encoder.key_chunk_size=501 \
#     slowrl.rollout.policy.temperature=0 \
#     slowrl.budget=1 \
#     slowrl.rollout.tokenized.query=false \
#     slowrl.rollout.tokenized.key=false \
#     slowrl.rollout.tokenized.value=false \
#     slowrl.rollout.tokenized.encoder=false \
#     # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n" \

# python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
#     slowrl.batch_size=4 \
#     slowrl.environment.num_nodes=300 \
#     slowrl.environment.norm_factor=90 \
#     slowrl.networks.encoder.query_chunk_size=501 \
#     slowrl.networks.encoder.key_chunk_size=501 \
#     slowrl.rollout.policy.temperature=0 \
#     slowrl.budget=1 \
#     slowrl.rollout.tokenized.query=false \
#     slowrl.rollout.tokenized.key=false \
#     slowrl.rollout.tokenized.value=false \
#     slowrl.rollout.tokenized.encoder=false \
#     # slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n" \

# python3 experiments/slowrl_validate.py --config-name config_exp_cvrp.yaml \
#     slowrl.batch_size=4 \
#     slowrl.environment.num_nodes=400 \
#     slowrl.environment.norm_factor=110 \
#     slowrl.networks.encoder.query_chunk_size=501 \
#     slowrl.networks.encoder.key_chunk_size=501 \
#     slowrl.rollout.policy.temperature=0 \
#     slowrl.budget=1 \
#     slowrl.checkpointing.restore_path="checkpoints/cvrp/pomo_n" \
#     slowrl.rollout.tokenized.query=false \
#     slowrl.rollout.tokenized.key=false \
#     slowrl.rollout.tokenized.value=false \
#     slowrl.rollout.tokenized.encoder=false