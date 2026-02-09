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

import functools
import pickle
from typing import Any, Tuple

import chex
import haiku as hk
import hydra
import jax
import jax.numpy as jnp
import jax.random as random
import omegaconf
from jumanji.types import TimeStep

import compass.trainers.routing.trainer_routing as trainer
from compass.environments.poppy_env import PoppyEnv
from compass.networks import Networks
from compass.trainers.routing.trainer_routing import generate_trajectory
from compass.trainers.trainer_utils import (
    ActingState,
    Information,
)
from compass.trainers.validation_utils import get_instances, get_params
from compass.utils.data import get_acting_keys
from compass.utils.metrics import get_metrics
from compass.utils.utils import compute_distance_matrix, spread_over_devices


def slowrl_rollout(
    cfg: omegaconf.DictConfig,
    environment: PoppyEnv,
    params: chex.ArrayTree,
    networks: Networks,
    problems: jnp.ndarray,
    start_positions: jnp.ndarray,
    acting_keys: jnp.ndarray,
) -> Tuple[ActingState, Tuple[TimeStep, Information]]:
    """Rollout a batch of agents on a batch of problems and starting points.

    Args:
        cfg: The rollout config.
        environment: The environment to rollout.
        params: Dictionary of parameters for all Networks.  Encoder params are assumed to be shared
            across all agents. There is only one decoder in the case of conditioned decoder. A population
            is implicitely created by the use of several behavior markers as input to the decoder.
        networks: The required networks.
        problems: A batch of N problems ([N, problem_size, 2]).
        start_positions: M starting positions for each problem-agent pair ([N, K, M]).
        acting_keys: M acting keys for each problem-agent pair ([N, K, M, 2]).

    Returns:
        # TODO
    """

    # split the params in encoder and decoder - those a merged in the training state
    encoder_params, non_encoder_params = hk.data_structures.partition(
        lambda m, n, p: "encoder" in m, params
    )

    decoder_params, adapt_param = hk.data_structures.partition(
        lambda m, n, p: "decoder" in m,
        non_encoder_params,
    )

    distance_matrices = jax.vmap(compute_distance_matrix, in_axes=(0,))(
        problems
    )

    aux_info = jnp.zeros_like(distance_matrices)
    if cfg.aux_info in ["log_dist"]:
        aux_info = -jnp.log(distance_matrices)

    elif cfg.aux_info in ["bias", "adapt_bias"]:
        # adaptation bias
        aux_info = jax.vmap(
            networks.adapt_fn.apply,
            in_axes=(
                None,
                0,
            ),
        )(adapt_param, distance_matrices)

    # initialise the embeddings for each problem
    embeddings = jax.vmap(networks.encoder_fn.apply, in_axes=(None, 0))(
        encoder_params, problems
    )

    @functools.partial(
        jax.vmap, in_axes=(0, 0, 0, None, 0, 0)
    )  # over N problems
    @functools.partial(
        jax.vmap, in_axes=(None, None, None, None, 0, 0)
    )  # over K agents - behaviors
    @functools.partial(
        jax.vmap, in_axes=(None, None, None, None, 0, 0)
    )  # M starting pos.
    def generate_trajectory_fn(
        problem,
        embeddings,
        aux_info,
        decoder_params,
        start_position,
        acting_key,
    ):
        return generate_trajectory(
            networks.decoder_fn.apply,
            cfg.policy.temperature,
            environment,
            problem,
            embeddings,
            aux_info,
            decoder_params,
            start_position,
            acting_key,
        )

    # generate the traj
    acting_state, (traj, info) = generate_trajectory_fn(
        problems,
        embeddings,
        aux_info,
        decoder_params,
        start_positions,
        acting_keys,
    )

    return acting_state, (traj, info)


def slowrl_validate(
    random_key,
    cfg: omegaconf.DictConfig,
    params: chex.ArrayTree = None,
    logger: Any = None,
) -> dict:
    """Run validation on input problems.
    Args:
        cfg: The config for validation.
        params: Dictionary of parameters for all Networks.  Encoder params are assumed to be shared
          across all agents, decoder params are assumed to have a leading dimension of shape K.
    Returns:
        metrics: A dictionary of metrics from the validation.
    """

    def log(metrics, used_budget, logger, key=None):
        metrics["used_budget"] = used_budget
        if logger:
            if key:
                metrics = {f"{key}/{k}": v for (k, v) in metrics.items()}
            logger.write(metrics)

    if cfg.rollout.decoder_pmap_axis == "pop":
        # TODO: Handle metric collection in this case.
        raise NotImplementedError

    @functools.partial(jax.pmap, axis_name="i")
    def run_validate(problems, start_positions, acting_keys):
        """Run the rollout on a batch of problems and return the episode return.
        Args:
            problems: A batch of N problems ([N, problem_size, 2]).
            start_positions: M starting positions for each problem-agent pair ([N, K, M]).
            acting_keys: M acting keys for each problem-agent pair ([N, K, M, 2]).
        Returns:
            episode_return: The total return matrix for each N problem, K agent, M starting position
            with size [N, K, M].
        """
        # split problems, start_positions and acting_keys into chunks of size batch_size.
        num_batches = int(round(len(problems) / cfg.batch_size, 0))

        problems = jnp.stack(jnp.split(problems, num_batches, axis=0), axis=0)
        start_positions = jnp.stack(
            jnp.split(start_positions, num_batches, axis=0)
        )
        acting_keys = jnp.stack(jnp.split(acting_keys, num_batches, axis=0))

        num_problems = problems.shape[1]

        if cfg.use_augmentations:
            problems = jax.vmap(jax.vmap(environment.get_augmentations))(
                problems
            )

            env_type = cfg.environment._target_.split(".")[-1]

            num_nodes = environment.get_problem_size() + (
                env_type == "PoppyCVRP"
            )

            problems = problems.reshape(
                num_batches, num_problems * 8, num_nodes, -1
            )

            # Note, the starting positions and acting keys are duplicated here.
            start_positions = jnp.repeat(start_positions, 8, axis=1)
            acting_keys = jnp.repeat(acting_keys, 8, axis=1)

        def body(_, x):
            problems, start_positions, acting_keys = x
            _, (traj, info) = slowrl_rollout(
                cfg=cfg.rollout,
                environment=environment,
                params=params,
                networks=networks,
                problems=problems,
                start_positions=start_positions,
                acting_keys=acting_keys,
            )
            info.metrics["rewards"] = traj.reward
            return None, info.metrics

        _, metrics = jax.lax.scan(
            body,
            init=None,
            xs=(problems, start_positions, acting_keys),
        )

        if cfg.use_augmentations:
            num_agents, num_start_positions = (
                start_positions.shape[-2],
                start_positions.shape[-1],
            )
            metrics = jax.tree_map(
                lambda x: x.reshape(
                    num_batches,
                    num_problems,
                    8,
                    num_agents,
                    num_start_positions,
                    -1,
                ).max(
                    2
                ),  # max on the pb augmentation dimension
                metrics,
            )

        # flatten batch dimension of metrics
        metrics = jax.tree_map(
            lambda x: x.reshape(*(-1,) + x.shape[2:]), metrics
        )
        episode_return = metrics["rewards"].sum(-1)  # [N, K, M]

        return episode_return

    # instantiate networks and environments
    networks = trainer.get_networks(cfg.networks)
    environment = hydra.utils.instantiate(cfg.environment)
    if not params:
        params = get_params(cfg.checkpointing)
        encoder_params, non_encoder_params = hk.data_structures.partition(
            lambda m, n, p: "encoder" in m, params
        )

        decoder_params, adapt_param = hk.data_structures.partition(
            lambda m, n, p: "decoder" in m,
            non_encoder_params,  # or whatever name you use
        )
        if cfg.checkpointing.restore_path.split("/")[0] == "data":
            decoder_params = jax.tree_util.tree_map(
                lambda x: x[0], decoder_params
            )
        params = hk.data_structures.merge(
            encoder_params,
            hk.data_structures.merge(decoder_params, adapt_param),
        )

    # define the number of starting points
    if cfg.num_starting_points < 0:
        num_starting_points = environment.get_problem_size()
    else:
        num_starting_points = cfg.num_starting_points

    # get a set of instances
    key = random.PRNGKey(cfg.problem_seed)
    problems, start_positions, acting_keys = get_instances(
        cfg.problems,
        key,
        environment,
        params,
        cfg.num_starting_points,
        cfg.same_start_position,
        pop_size=cfg.validation_pop_size,
    )

    # from now one, we want to use optimally a given budget
    print("Num starting points: ", num_starting_points)
    budget = cfg.budget * num_starting_points

    print("Budget: ", budget)

    # replicate them over the devices
    devices = jax.local_devices()

    # put while loop here - keep all values
    used_budget = 0
    best_episode_return = None

    while used_budget < budget:
        # update the acting keys - for stochasticity
        new_acting_keys = cfg.new_acting_keys
        if new_acting_keys:
            random_key, subkey = jax.random.split(random_key)
            acting_keys = get_acting_keys(
                subkey,
                num_starting_points,
                cfg.problems.num_problems,
                cfg.validation_pop_size,
            )
            acting_keys = spread_over_devices(acting_keys, devices=devices)

        # run the validation episodes
        episode_return = run_validate(problems, start_positions, acting_keys)
        episode_return = jnp.concatenate(episode_return, axis=0)

        latest_batch_best = episode_return.max((-1, -2))
        if used_budget == 0:
            best_episode_return = latest_batch_best
        else:
            # get latest best
            best_episode_return = jnp.concatenate(
                [best_episode_return[:, None], latest_batch_best[:, None]],
                axis=1,
            ).max(-1)

        if environment.is_reward_negative():
            ret_sign = -1
        else:
            ret_sign = 1
        return_str = environment.get_reward_string()

        # get latest batch min, mean, max and std
        latest_batch_best_sp = episode_return.max(-1)
        latest_batch_min = latest_batch_best_sp.min(-1)
        latest_batch_mean = latest_batch_best_sp.mean(-1)
        latest_batch_std = latest_batch_best_sp.std(-1)

        # Make new metrics dictionary which will be all the returned statistics.
        metrics = {
            f"{return_str}_latest_batch": ret_sign * latest_batch_best.mean(),
            f"{return_str}": ret_sign * best_episode_return.mean(),
            f"{return_str}_latest_min": ret_sign * latest_batch_min.mean(),
            f"{return_str}_latest_mean": ret_sign * latest_batch_mean.mean(),
            f"{return_str}_latest_std": latest_batch_std.mean(),
        }

        metrics = get_metrics(
            metrics,
            episode_return,
            compute_expensive_metrics=cfg.compute_expensive_metrics,
        )

        # update the used budget
        used_budget += cfg.validation_pop_size * num_starting_points
        print("Used budget: ", used_budget)

        log(metrics, used_budget, logger, "slowrl")

    data = ret_sign * best_episode_return

    checkpoint_path = cfg.checkpointing.restore_path.split("/")

    filename = checkpoint_path[-1] + ".pkl"
    print(filename)

    path = "data/slowrl_results/" + checkpoint_path[-2] + "/" + filename

    with open(path, "wb") as f:
        pickle.dump(data.tolist(), f)

    return metrics
