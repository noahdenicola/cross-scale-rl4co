from typing import Union

import haiku as hk
import jax
import jax.numpy as jnp
from chex import Array

from compass.environments.cvrp.types import Observation as CVRPObservation
from compass.environments.cvrp.utils import DEPOT_IDX
from compass.environments.tsp.types import Observation as TSPObservation
from compass.networks.base_large import DecoderBase, EncoderBase
from compass.networks.efficient_mha import EfficientMultiHeadAttention


class CVRPEncoder(EncoderBase):
    # Modified for CVRP according to original source code: https://github.com/yd-kwon/POMO/blob/master/NEW_py_ver/CVRP/POMO/CVRPModel.py (~line 116)
    def get_problem_projection(self, problem: Array) -> Array:
        proj_depot = hk.Linear(self.model_size, name="depot_encoder")
        proj_nodes = hk.Linear(self.model_size, name="nodes_encoder")
        return jnp.where(
            jnp.zeros((problem.shape[0], 1)).at[DEPOT_IDX].set(1),
            proj_depot(problem),
            proj_nodes(problem),
        )


# CONCAT Tokenization
class CVRPTokenizedEncoder(CVRPEncoder):
    def __init__(
        self,
        num_layers,
        num_heads,
        key_size,
        model_size=None,
        expand_factor=4,
        name="encoder",
        token_size=1,
        key_chunk_size=100,
        query_chunk_size=100,
    ):
        super().__init__(
            num_layers=num_layers,
            num_heads=num_heads,
            key_size=key_size,
            model_size=model_size,
            expand_factor=expand_factor,
            key_chunk_size=key_chunk_size,
            query_chunk_size=query_chunk_size,
            name=name,
        )
        self.token_size = token_size

    def __call__(
        self,
        problem: Array,
        token: Array,
        tokenized: bool = False,
    ) -> Array:

        if tokenized:
            repeated_token = jnp.repeat(
                jnp.expand_dims(token, axis=0),
                repeats=problem.shape[0],
                axis=0,
            )

            problem = jnp.concatenate([problem, repeated_token], axis=1)

        x = self.get_problem_projection(problem)

        for i in range(self.num_layers):
            mha = EfficientMultiHeadAttention(
                num_heads=self.num_heads,
                key_size=self.key_size,
                model_size=self.model_size,
                w_init_scale=1 / self.num_layers,
                name=f"mha_{i}",
                precision=jax.lax.Precision.DEFAULT,
                query_chunk_size=self.query_chunk_size,
                key_chunk_size=self.key_chunk_size,
            )
            norm1 = hk.LayerNorm(
                axis=-1,  # should be batch norm according to Kool et al.
                create_scale=True,
                create_offset=True,
                name=f"norm_{i}a",
            )

            x = norm1(x + mha(query=x, key=x, value=x))

            mlp = hk.nets.MLP(
                output_sizes=[
                    self.expand_factor * self.model_size,
                    self.model_size,
                ],
                activation=jax.nn.relu,
                activate_final=False,
                name=f"mlp_{i}",
            )
            # should be batch norm according to POMO
            norm2 = hk.LayerNorm(
                axis=-1,
                create_scale=True,
                create_offset=True,
                name=f"norm_{i}b",
            )
            x = norm2(x + mlp(x))

        return x


class CVRPDecoder(DecoderBase):
    def get_context(self, observation: CVRPObservation, embeddings: Array) -> Array:  # type: ignore[override]
        return jnp.concatenate(
            [
                embeddings.mean(0),
                embeddings[observation.position],
                observation.capacity[None],
            ],
            axis=0,
        )[
            None
        ]  # [1, 2*128+1=257,]

    def get_transformed_attention_mask(self, attention_mask: Array) -> Array:
        return jnp.where(attention_mask, 0, 1)


# CONCAT Tokenization
class CVRPTokenizedDecoder(CVRPDecoder):
    def __init__(
        self,
        num_heads,
        key_size,
        model_size=128,
        name="decoder",
        eas_training=False,
        token_size=1,
        key_chunk_size=100,
        query_chunk_size=100,
    ):
        super().__init__(
            num_heads=num_heads,
            key_size=key_size,
            model_size=model_size,
            name=name,
            eas_training=eas_training,
            key_chunk_size=key_chunk_size,
            query_chunk_size=query_chunk_size,
        )

        self.token_size = token_size

    def __call__(
        self,
        observation: Union[TSPObservation, CVRPObservation],
        embeddings: Array,
        token: Array,
        tokenized_encoder: bool = False,
        tokenized_query: bool = False,
        tokenized_key: bool = False,
        tokenized_value: bool = False,
    ) -> Array:
        context = self.get_context(observation, embeddings)  # [1, 2*128+1=257,]

        if self.eas_training:
            context = jax.lax.stop_gradient(context)

        if tokenized_query:
            context = jnp.concatenate(
                [context, jnp.expand_dims(token, axis=0)], axis=1
            )  # with token: [1, 257 + 1 (token_dim)]

        mha = EfficientMultiHeadAttention(
            num_heads=self.num_heads,
            key_size=self.key_size,
            model_size=self.model_size,
            w_init_scale=1,
            name="mha_dec",
            precision=jax.lax.Precision.DEFAULT,
            query_chunk_size=self.query_chunk_size,
            key_chunk_size=self.key_chunk_size,
        )

        mha_value = embeddings
        if tokenized_value:
            repeated_token = jnp.repeat(
                jnp.expand_dims(token, axis=0),
                repeats=embeddings.shape[0],
                axis=0,
            )

            mha_value = jnp.concatenate([embeddings, repeated_token], axis=1)

        mha_key = embeddings
        if tokenized_key:
            mha_key = mha_value

        attention_mask = jnp.expand_dims(observation.action_mask, (0, 1))
        context = mha(
            query=context,
            key=mha_key,
            value=mha_value,
            mask=self.get_transformed_attention_mask(attention_mask),
        )  # --> [128]

        attn_logits = (
            embeddings @ context.squeeze() / jnp.sqrt(self.model_size)
        )  # --> [num_cities/items]
        attn_logits = 10 * jnp.tanh(attn_logits)  # clip to [-10,10]

        return attn_logits
