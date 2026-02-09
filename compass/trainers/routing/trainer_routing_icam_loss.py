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
import time

import chex
import haiku as hk
import hydra
import jax
import jax.numpy as jnp
import omegaconf
import optax
from jax import random

import compass.trainers.routing.validation_routing as validation
from compass.networks import DecoderBase, EncoderBase
from compass.trainers.routing.trainer_routing import (
    get_networks,
    get_optimizer,
    init_training_state,
    rollout,
)
from compass.trainers.trainer_utils import (
    TrainingStateRouting as TrainingState,
)
from compass.trainers.trainer_utils import (
    set_policy,
)
from compass.utils import (
    create_checkpoint_directory,
    fetch_from_first_device,
    prepare_problem_batch,
    reduce_from_devices,
    save_checkpoint,
)


def get_loss(cfg_loss=None):
    def calculate_loss(traj, info, scaling_factor: float) -> chex.Array:
        """Calculate the loss of our population."""
        # sum rewards over the traj
        returns = scaling_factor * traj.reward.sum(-1)  # [N, K, M]

        # Flatten to get all trajectories per instance
        returns_flat = returns.reshape(returns.shape[0], -1)  # [N, K*M]

        # Shared baseline across ALL trajectories for each instance
        baseline = returns_flat.mean(-1, keepdims=True)  # [N, 1]

        # Calculate advantages
        advantages_flat = returns_flat - baseline  # [N, K*M]

        # Reshape back to original structure
        advantages = advantages_flat.reshape(returns.shape)  # [N, K, M]

        # extract and sum the logprobs over the traj
        logprob_traj = info.extras["logprob"].sum(-1)  # [N, K, M]

        loss = -jnp.mean(advantages * logprob_traj)

        return jnp.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    def calculate_icam_loss(
        traj, info, scaling_factor: float = 1
    ) -> chex.Array:
        """Calculate the icam loss of our population."""

        pomo_loss = calculate_loss(traj, info, scaling_factor)

        # sum rewards over the traj
        returns = scaling_factor * traj.reward.sum(-1)  # [N, K, M]

        # reshape for topK
        returns_flat = returns.reshape(returns.shape[0], -1)  # [N, K*M]

        # Compute baseline from ALL trajectories (paper's approach)
        full_baseline = returns_flat.mean(-1, keepdims=True)  # [N, 1]

        # Get top-k indices and select top-k trajectories
        _, indices = jax.lax.top_k(returns_flat, cfg_loss.k)  # [N, k]
        batch_indices = jnp.arange(returns_flat.shape[0])[:, None]  # [N, 1]
        returns_topk = returns_flat[batch_indices, indices]  # [N, k]

        # Apply baseline computed from ALL trajectories to top-k trajectories
        advantages = returns_topk - full_baseline  # [N, k]

        # Same process for logprobs...
        logprob_traj = info.extras["logprob"].sum(-1)  # [N, K, M]
        logprob_flat = logprob_traj.reshape(
            logprob_traj.shape[0], -1
        )  # [N, K*M]
        logprob_topk = logprob_flat[batch_indices, indices]  # [N, k]

        top_loss = -jnp.mean(advantages * logprob_topk)
        loss = pomo_loss + cfg_loss.beta * top_loss

        return jnp.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    if not cfg_loss:
        return calculate_loss
    else:
        if cfg_loss.name == "icam":
            return calculate_icam_loss
        else:
            return calculate_loss


class Trainer:
    def __init__(
        self,
        cfg: omegaconf.DictConfig,
        logger,
    ):
        """Init a few elements and define the way n grad steps are applied."""

        self.cfg = cfg
        self.logger = logger
        self.environment = hydra.utils.instantiate(cfg.environment)
        self.networks = get_networks(cfg.networks)
        create_checkpoint_directory(cfg, self.logger)
        self.training_state = init_training_state(
            cfg, self.networks, self.environment
        )

        self.compute_loss = get_loss()

        # training instance sizes
        self.instance_sizes = []
        if cfg.training_sizes[-1] == -1:
            for i in range(
                cfg.training_sizes[0],
                cfg.training_sizes[1] + cfg.training_sizes[2],
                cfg.training_sizes[2],
            ):
                self.instance_sizes.append(i)
        else:
            self.instance_sizes = cfg.training_sizes

        self.tour_lengths = {}
        if len(cfg.tour_lengths) > 0:
            for i, size in enumerate(self.instance_sizes):
                self.tour_lengths.update({str(size): cfg.tour_lengths[i]})

        self.norm_factors = []
        for size in self.instance_sizes:
            self.norm_factors.append(int(((size - 100) / 50) * 10 + 50))

        self.sgd_step_funcs = []

        self.cfg.validation.num_devices = self.cfg.num_devices

        if (
            self.cfg.validation.use_augmentations
            and "Knapsack" in cfg.environment._target_
        ):
            raise ValueError(
                "Knapsack's problem instances cannot be augmented, set "
                "'use_augmentations' in config.validate to False."
            )

    def get_sgd_step_fn(self, environment, compute_loss):

        def sgd_step(training_state):
            """Apply a gradient step.

            training_state contains:

            params: with the encoder and the conditioned decoder - each once only
            decoder_params: the decoder_params from the training phase
            behavior_markers: all the behavior markers (training_sample_size, behavior_dim)
            optimizer_state: optax.OptState
            num_steps: jnp.int32
            key: PRNGKey
            extras: Optional[dict] = field(default_factory=dict)
            """

            # define fn to rollout and compute loss
            def loss_and_output(params, problems, start_positions, acting_keys):
                # rollout all decoders on all pbs/starting points
                state, (traj, info) = rollout(
                    cfg=self.cfg.rollout,
                    environment=environment,
                    params=params,
                    networks=self.networks,
                    problems=problems,
                    start_positions=start_positions,
                    acting_keys=acting_keys,
                )

                # Mask logprob's for steps where the environement was done.
                #  - traj.observation.is_done = [0,0,...,0,1,1,...] with the first 1 at the terminal step.
                #  - we want to mask everything *after* the last step, hence the roll & setting the
                #    first step to always (obviously) not be done.
                is_done = (
                    jnp.roll(traj.observation.is_done, 1, axis=-1)
                    .at[..., 0]
                    .set(0)
                )
                info.extras["logprob"] *= 1 - is_done

                # get loss
                # scale returns for large instances
                if len(self.tour_lengths) > 0:
                    base = self.tour_lengths["100"]
                    scale_factor = (
                        base
                        / self.tour_lengths[str(environment.get_problem_size())]
                    )
                else:
                    scale_factor = 1

                loss = compute_loss(traj, info, scaling_factor=scale_factor)

                # Log loss and returns.
                info.metrics["loss"] = loss

                episode_return = traj.reward.sum(-1)  # [N, K, M]
                if environment.is_reward_negative():
                    ret_sign = -1
                else:
                    ret_sign = 1

                return_str = environment.get_reward_string()

                # store metrics
                info.metrics[f"{return_str}"] = (
                    ret_sign * episode_return.max((-1, -2)).mean()
                )
                if self.cfg.training_sample_size > 1:
                    info.metrics[f"{return_str}_rand_agent"] = (
                        ret_sign * episode_return.max(-1).mean()
                    )
                if self.cfg.num_starting_positions != 1:
                    info.metrics[f"{return_str}_rand_start"] = (
                        ret_sign * episode_return.max(-2).mean()
                    )
                if (self.cfg.training_sample_size > 1) and (
                    self.cfg.num_starting_positions != 1
                ):
                    info.metrics[f"{return_str}_rand_agent+start"] = (
                        ret_sign * episode_return.mean()
                    )

                return loss, (state, (traj, info))

            # Prepare batch of problems, start positions and acting keys.
            key, problem_key = random.split(training_state.key, 2)

            if self.cfg.rollout.encoder_pmap_axis == "pop":
                num_problems = self.cfg.batch_size
                duplicate_problems_on_each_device = True
            else:
                num_problems = self.cfg.batch_size // self.cfg.num_devices
                duplicate_problems_on_each_device = False

            if self.cfg.rollout.decoder_pmap_axis == "pop":
                num_agents = (
                    self.cfg.training_sample_size // self.cfg.num_devices
                )
            else:
                num_agents = self.cfg.training_sample_size

            if duplicate_problems_on_each_device:
                # Distribute the problem key from the first device to all devices.
                problem_key = jax.lax.all_gather(problem_key, "i", axis=0)[0]

            # prepare set of instances and starting positions
            problems, start_positions, acting_keys = prepare_problem_batch(
                prng_key=problem_key,
                environment=environment,
                num_problems=num_problems,
                num_agents=num_agents,
                num_start_positions=self.cfg.num_starting_positions,
                same_start_position=self.cfg.same_start_position,
                duplicate_problems_on_each_device=duplicate_problems_on_each_device,
            )

            params = training_state.params
            optimizer_state = training_state.optimizer_state

            # get gradients
            grads, (_state, (_traj, info)) = jax.grad(
                loss_and_output,
                has_aux=True,
            )(
                params,
                problems,
                start_positions,
                acting_keys,
            )

            if self.cfg.num_devices > 1:
                # Taking the mean across all devices to keep params in sync.
                grads = jax.lax.pmean(grads, axis_name="i")

            updates, optimizer_state = get_optimizer(self.cfg.optimizer).update(
                grads, optimizer_state, params=params
            )

            # update parameters
            params = optax.apply_updates(params, updates)

            # create new training state
            training_state = TrainingState(
                params=params,
                optimizer_state=optimizer_state,
                key=key,
                num_steps=training_state.num_steps + 1,
                extras=training_state.extras,
            )

            return training_state, info.metrics

        return sgd_step

    def get_sgd_func(self, loss_func):
        sgd_step_funcs = []

        for new_size, new_norm_factor in zip(
            self.instance_sizes, self.norm_factors
        ):
            if self.cfg.env_name == "tsp":
                self.cfg.environment.num_cities = new_size
            elif self.cfg.env_name == "cvrp":
                self.cfg.environment.num_nodes = new_size
                self.cfg.environment.norm_factor = new_norm_factor

            print(self.cfg.environment)
            environment = hydra.utils.instantiate(self.cfg.environment)

            sgd_step_funcs.append(self.get_sgd_step_fn(environment, loss_func))

        @functools.partial(jax.pmap, axis_name="i")
        def n_sgd_steps(training_state):

            def step_func(state: TrainingState, key):

                change_cond = 1 - jnp.sign(
                    state.num_steps % self.cfg.instance_size_freq
                )

                new_size_index = jax.random.randint(
                    key,
                    (),
                    minval=0,
                    maxval=len(sgd_step_funcs),
                )

                new_index = (1 - change_cond) * state.extras[
                    "instance_size_index"
                ] + change_cond * new_size_index

                state.extras.update({"instance_size_index": new_index})

                state, metrics = jax.lax.switch(
                    state.extras["instance_size_index"][0],
                    sgd_step_funcs,
                    state,
                )

                return state, metrics

            # TODO: check that training.key changes here
            training_state.key, sub_key = jax.random.split(training_state.key)
            n_keys = jax.random.split(sub_key, self.cfg.num_jit_steps)

            # apply sequentially nb of steps
            training_state, metrics = jax.lax.scan(
                step_func,
                init=training_state,
                xs=n_keys,
                # length=self.cfg.num_jit_steps,
            )

            # Average metrics over all jit-ted steps.
            metrics = jax.tree_map(lambda x: x.mean(0), metrics)

            return training_state, metrics

        return n_sgd_steps

    def update_lr(self, cfg_loss):
        self.cfg.optimizer.encoder.lr = cfg_loss.lr
        self.cfg.optimizer.decoder.lr = cfg_loss.lr

    def train(self):  # noqa: CCR001
        """Main method of the trainer class. Handle the training of compass."""

        random_key = jax.random.PRNGKey(self.cfg.seed)
        _, size_key = jax.random.split(random_key)

        # pre-compile sgd_funcs
        n_sgd_steps = self.get_sgd_func(loss_func=get_loss())

        def get_n_steps():
            if self.cfg.num_devices > 1:
                n_steps = fetch_from_first_device(self.training_state.num_steps)
            else:
                n_steps = self.training_state.num_steps
            return n_steps

        def log(metrics, key=None):
            metrics["step"] = get_n_steps()
            if self.logger:
                if key:
                    metrics = {f"{key}/{k}": v for (k, v) in metrics.items()}
                self.logger.write(metrics)

        # update mixed precision mode
        set_train_policy = lambda: set_policy(
            modules=[EncoderBase, DecoderBase, hk.MultiHeadAttention],
            use_half=self.cfg.use_half_precision,
        )
        set_validation_policy = lambda: set_policy(
            modules=[EncoderBase, DecoderBase, hk.MultiHeadAttention],
            use_half=self.cfg.validation.use_half_precision,
        )

        set_train_policy()

        stage_3 = False

        # main loop of the method
        while get_n_steps() <= self.cfg.num_steps:
            # do validation step (under condition)
            if get_n_steps() % self.cfg.validation_freq == 0:
                set_validation_policy()
                t = time.time()

                # fetch the training state
                training_state = fetch_from_first_device(self.training_state)

                # compute validation metrics
                random_key, subkey = jax.random.split(random_key)
                metrics = validation.validate(
                    subkey,
                    self.cfg.validation,
                    training_state.params,
                )
                jax.tree_map(
                    lambda x: x.block_until_ready(), metrics
                )  # For accurate timings.
                metrics["total_time"] = time.time() - t
                if self.cfg.num_devices > 1:
                    metrics = reduce_from_devices(metrics, axis=0)
                log(metrics, "validate")

                set_train_policy()

                reward_str = self.environment.get_reward_string()

                # save checkpoints
                if self.cfg.checkpointing.save_checkpoint:
                    training_state = fetch_from_first_device(
                        self.training_state
                    ).replace(key=self.training_state.key)
                    save_checkpoint(
                        self.cfg,
                        training_state,
                        self.logger,
                    )

                    if (
                        metrics[reward_str]
                        > training_state.extras["best_reward"]
                        and self.cfg.checkpointing.keep_best_checkpoint
                    ):
                        save_checkpoint(
                            self.cfg,
                            training_state,
                            self.logger,
                            fname_prefix="best_",
                        )

                        extras = self.training_state.extras
                        extras.update(
                            {
                                "best_reward": jnp.ones_like(
                                    extras["best_reward"]
                                )
                                * metrics[reward_str]
                            }
                        )

                        self.training_state = TrainingState(
                            params=self.training_state.params,
                            optimizer_state=self.training_state.optimizer_state,
                            num_steps=self.training_state.num_steps,
                            key=self.training_state.key,
                            extras=extras,
                        )

                    print(f"Saved checkpoint at step {get_n_steps()}")

            if (
                get_n_steps()
                % self.cfg.checkpointing.intermediate_saving_frequency
                == 0
            ):
                # save the checkpoints at regular intervals
                if self.cfg.checkpointing.save_checkpoint:
                    training_state = fetch_from_first_device(
                        self.training_state
                    ).replace(key=self.training_state.key)

                    save_checkpoint(
                        self.cfg,
                        training_state,
                        self.logger,
                        fname_prefix=f"step_{get_n_steps()}_",
                    )

            t = time.time()

            # apply n gradient steps - training is here
            self.training_state, metrics = n_sgd_steps(self.training_state)

            # stage 3
            if (
                self.cfg.loss.name == "icam"
                and get_n_steps() >= self.cfg.loss.start
            ) and not stage_3:

                # this will slow down training for a jit step
                self.update_lr(self.cfg.loss)
                n_sgd_steps = self.get_sgd_func(get_loss(self.cfg.loss))

                stage_3 = True
                print("Switched to ICAM loss")
                print(
                    "lr set to: ",
                    self.cfg.optimizer.encoder.lr,
                    self.cfg.optimizer.decoder.lr,
                )

            jax.tree_map(
                lambda x: x.block_until_ready(), metrics
            )  # For accurate timings.

            if self.cfg.num_devices > 1:
                metrics = reduce_from_devices(metrics, axis=0)

            metrics["step_time"] = (time.time() - t) / self.cfg.num_jit_steps

            # handle the logging
            log(metrics, "train")
