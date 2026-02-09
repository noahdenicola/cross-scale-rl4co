# Copyright 2023 InstaDeep Ltd
#
# Licensed under the Creative Commons BY-NC-SA 4.0 License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path

import hydra
import jax
import omegaconf
from train import create_logger

from compass.trainers import slowrl_validate_packing, slowrl_validate_routing
from compass.utils.logger import EnsembleLogger, NeptuneLogger, TerminalLogger


def create_logger(cfg) -> EnsembleLogger:
    loggers = []

    if "terminal" in cfg.logger:
        loggers.append(TerminalLogger(**cfg.logger.terminal))

    if "neptune" in cfg.logger:
        neptune_config = {}
        neptune_config["name"] = cfg.logger.neptune.name
        neptune_config["project"] = cfg.logger.neptune.project
        neptune_config["tags"] = [
            f"{cfg.algo_name}",
            "slowrl",
            f"{cfg.env_name}",
            "final-exp",
        ]
        neptune_config["parameters"] = cfg

        loggers.append(NeptuneLogger(**neptune_config))

    # return the loggers
    return EnsembleLogger(loggers)


@hydra.main(
    config_path="config",
    version_base=None,
    config_name="config_exp_tsp",
)
def run(cfg: omegaconf.DictConfig) -> None:
    # Check and configure the available devices.
    slowrl_cfg = cfg.slowrl

    available_devices = len(jax.local_devices())
    if slowrl_cfg.num_devices < 0:
        slowrl_cfg.num_devices = available_devices
        print(f"Using {available_devices} available device(s).")
    else:
        assert (
            available_devices >= slowrl_cfg.num_devices
        ), f"{slowrl_cfg.num_devices} devices requested but only {available_devices} available."

    # create a logger
    cfg.logger.neptune.name = "slowrl-" + cfg.logger.neptune.name
    logger = create_logger(cfg)

    key = jax.random.PRNGKey(slowrl_cfg.problem_seed)

    if cfg.env_name == "jssp":
        metrics = slowrl_validate_packing(
            random_key=key,
            cfg=slowrl_cfg,
            params=None,
            logger=logger,
        )
    else:
        metrics = slowrl_validate_routing(
            random_key=key,
            cfg=slowrl_cfg,
            params=None,
            logger=logger,
        )

    if metrics:
        print(metrics)

        # send slowrl results to neptune
        checkpoint_path = slowrl_cfg.checkpointing.restore_path.split("/")

        filename = checkpoint_path[-1] + ".pkl"
        path = "data/slowrl_results/" + checkpoint_path[-2] + "/" + filename
        print(path)
        logger.write_artifact({filename: Path(path).as_posix()})

    # send problems to neptune
    if slowrl_cfg.problems.print_problems:
        problem_path = (
            slowrl_cfg.problems.print_path
            + str(slowrl_cfg.environment._target_.split(".")[-1][-3:])
            + str(slowrl_cfg.environment.num_nodes)
            + ".pkl"
        )
        problem_filename = (
            str(slowrl_cfg.environment._target_.split(".")[-1][-3:])
            + str(slowrl_cfg.environment.num_nodes)
            + "_n"
            + str(slowrl_cfg.problems.num_problems)
            + ".pkl"
        )

        logger.write_artifact({problem_filename: Path(problem_path).as_posix()})


if __name__ == "__main__":
    run()
