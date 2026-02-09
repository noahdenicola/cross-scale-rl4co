# #!/bin/bash

# # 1 s.p.
# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.num_starting_points=1 slowrl.use_augmentations=True slowrl.budget=200

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.environment.num_cities=150 slowrl.num_starting_points=1 slowrl.use_augmentations=True slowrl.budget=200

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.environment.num_cities=200 slowrl.num_starting_points=1 slowrl.use_augmentations=True slowrl.budget=200

# # Full sp
# python3 experiments/slowrl_validate.py

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.environment.num_cities=150 slowrl.use_augmentations=True slowrl.budget=200

# python3 experiments/slowrl_validate.py --config-name config_exp_tsp.yaml slowrl.environment.num_cities=200 slowrl.use_augmentations=True slowrl.budget=200


./experiments/tsp/slowrl_pomo_n_greedy.sh
./experiments/cvrp/slowrl_pomo_n_greedy.sh

