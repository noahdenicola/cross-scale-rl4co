from typing import Union

import haiku as hk
import jax
import jax.numpy as jnp
from chex import Array

from compass.environments.cvrp.types import Observation as CVRPObservation
from compass.environments.tsp.types import Observation as TSPObservation
from compass.networks.base_large import DecoderBase, EncoderBase
from compass.networks.efficient_mha import EfficientMultiHeadAttention


class TSPEncoder(EncoderBase):
    def get_problem_projection(self, problem: Array) -> Array:
        proj = hk.Linear(self.model_size, name="encoder")
        return proj(problem)


# CONCAT Tokenization
class TSPTokenizedEncoder(TSPEncoder):
    def __init__(
        self,
        num_layers,
        num_heads,
        key_size,
        model_size=None,
        expand_factor=4,
        name="encoder",
        token_dim=1,
        key_chunk_size=100,
        query_chunk_size=100,
        use_norm_1=True,
        use_norm_2=True,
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
        self.token_di_1m = token_dim
        self.use_norm_1 = use_norm_1
        self.use_norm_2 = use_norm_2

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

            if self.use_norm_1:
                norm1 = hk.LayerNorm(
                    axis=-1,  # should be batch norm according to Kool et al.
                    create_scale=True,
                    create_offset=True,
                    name=f"norm_{i}a",
                )
                x = norm1(x + mha(query=x, key=x, value=x))
            else:
                x = x + mha(query=x, key=x, value=x)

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

            if self.use_norm_2:
                norm2 = hk.LayerNorm(
                    axis=-1,
                    create_scale=True,
                    create_offset=True,
                    name=f"norm_{i}b",
                )
                x = norm2(x + mlp(x))
            else:
                x = x + mlp(x)

        return x


class TSPDecoder(DecoderBase):
    def get_context(
        self, observation: TSPObservation, embeddings: Array
    ) -> Array:  # type: ignore[override]

        return jnp.concatenate(
            [
                embeddings.mean(0),
                embeddings[observation.position],
                embeddings[observation.start_position],
            ],
            axis=0,
        )[
            None
        ]  # [1, 3*128=384,]

    def get_transformed_attention_mask(self, attention_mask: Array) -> Array:
        return attention_mask


# CONCAT Tokenization
class TSPTokenizedDecoder(TSPDecoder):
    def __init__(
        self,
        num_heads,
        key_size,
        model_size=128,
        name="decoder",
        eas_training=False,
        token_dim=1,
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

        self.token_dim = token_dim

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
        context = self.get_context(observation, embeddings)  # [1, 3*128=384,]

        if self.eas_training:
            context = jax.lax.stop_gradient(context)

        if tokenized_query:
            context = jnp.concatenate(
                [context, jnp.expand_dims(token, axis=0)], axis=1
            )  # with token: [1, 384 + 1 (token_dim)]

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
