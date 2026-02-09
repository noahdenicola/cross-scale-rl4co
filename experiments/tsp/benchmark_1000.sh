#!/bin/bash

# greedy 100 - 500 + 1000
./experiments/tsp/greedy_100_500_25.sh

# greedy 600 - 900
./experiments/tsp/600_900_exp.sh

# slowrl 100, 200, 500, 1000
./experiments/tsp/icam_bench.sh
