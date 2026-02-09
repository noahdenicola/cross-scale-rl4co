# Cross-Scale RL4CO Training

**Cross-Scale Training in Reinforcement Learning for Routing Optimisation**

**Author**: Noah De Nicola  
**Institution**: University of Cape Town  
**Year**: 2026

## Research Overview 🔬

This repository contains the implementation and experimental code for a master's thesis investigating **cross-scale training** in Reinforcement Learning for Combinatorial Optimization (RL4CO).

### The Question

The RL4CO community has widely adopted cross-scale training—exposing models to varying instance sizes during training—based on claims that it improves generalization to large out-of-distribution problems. However, prior work found no generalization benefit at small scales. Does this practice remain justified at the scales used by contemporary methods?

### What We Do

We conduct the first systematic evaluation of cross-scale training at large scales (100-5000 nodes) on TSP and CVRP using [POMO](https://arxiv.org/abs/2010.16011) as the base model. Specifically, we:

- **Test generalization claims**: Compare cross-scale vs. single-scale training on out-of-distribution instances up to 5000 nodes
- **Quantify performance tradeoffs**: Measure how training distribution choices affect in-distribution vs. out-of-distribution performance
- **Evaluate architectural interactions**: Test whether instance-aware features (scale/distance information) specifically benefit from cross-scale training
- **Assess inference strategy limits**: Determine if policy adaptation methods ([EAS](https://arxiv.org/abs/2106.05126), [COMPASS](https://arxiv.org/abs/2311.13569)) can compensate for poor base representations at large scales

**Full thesis**: [Link when available]

## Attribution & Original Sources

This repo builds upon the following open-source projects:

### COMPASS Framework
- **Paper**: Chalumeau et al., "Combinatorial Optimization with Policy Adaptation using Latent Space Search", NeurIPS 2023
- **Repository**: https://github.com/instadeepai/compass
- **Authors**: Felix Chalumeau, Shikha Surana, Clément Bonnet, Nathan Grinsztajn, Arnu Pretorius, Alexandre Laterre, Thomas D. Barrett
- **Copyright**: © 2023 InstaDeep Ltd
- **License**: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **Usage**: Codebase structure and implementation framework

### MEMENTO Efficient Attention
- **Repository**: https://github.com/instadeepai/memento
- **Copyright**: © 2024 InstaDeep Ltd
- **Usage**: Efficient attention mechanisms (`compass/networks/efficient_*.py`)

---

**Modifications**: This derivative work implements POMO-based methods with cross-scale training extensions to the original COMPASS framework. The `compass/` directory structure is preserved for compatibility.

**License**: This work is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) to comply with the ShareAlike requirement. All code is used in accordance with respective original licenses.


## Code Overview 📁

This repository maintains the COMPASS codebase structure:

- `compass/`: Core implementation
  - `environments/`: CO problem implementations (TSP, CVRP, JSSP)
  - `networks/`: Neural network architectures with efficient attention
  - `trainers/`: Training procedures for POMO, COMPASS, and EAS
  - `utils/`: Utility functions
- `data/`: Datasets, validation sets, and trained checkpoints
- `experiments/`: Training and evaluation scripts with configuration files

The repository includes implementations of multiple baselines:
- **POMO-N** (main branch): Primary research implementation 
- **COMPASS**: Original latent space search method
- **EAS**: Embedding adaptation baseline (`compass/trainers/eas_emb.py`)

### Installation 🛠️
We recommend using docker to run the code. 
The docker image can be built using the following command, for TPU version:
```
make docker_build_tpu
```
or for local (GPU or CPU) version:
```
make docker_build_local
```

To start and enter docker container run the following commands:
```
make docker_start
make docker_enter
```

### Training 🏋️‍

To train on a given problem, run the following command:
```
python experiments/train.py --config-name config_name.yaml
```
where `config_name` can be changed to
- `config_exp_tsp.yaml` for TSP
- `config_exp_cvrp.yaml` for CVRP 

### Evaluation 📊
We provide two different evaluation scripts:

- `validate.py` which runs the evaluation of compass for the fast (small budget) setting.
- `slowrl_validate.py` which runs the full evaluation process for compass given the entire budget of rollouts.

## Acknowledgements 🙏

This research was supported with Cloud TPUs
from Google's [TPU Research Cloud](https://sites.research.google/trc/about/) (TRC) 🌤.


## Citation ✏️

If you use this work, please cite both the original COMPASS paper and this research:
```
@article{compass2023,
  title={Combinatorial Optimization with Policy Adaptation using Latent Space Search},
  author={Felix Chalumeau and Shikha Surana and Clément Bonnet and Nathan Grinsztajn and 
  Arnu Pretorius and Alexandre Laterre and Thomas D. Barrett},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023}
}
```
```
@mastersthesis{denicola2026cross,
  title={Cross-Scale Training in Reinforcement Learning for Routing Optimisation},
  author={De Nicola, Noah},
  year={2026},
  school={University of Cape Town}
}
```