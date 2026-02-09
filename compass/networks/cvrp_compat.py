from typing import Union

import jax
import jax.numpy as jnp
from chex import Array

from compass.environments.cvrp.types import Observation as CVRPObservation
from compass.environments.tsp.types import Observation as TSPObservation
from compass.networks.cvrp_large import CVRPDecoder
from compass.networks.efficient_mha import EfficientMultiHeadAttention


class CVRPCompatDecoder(CVRPDecoder):
    def __init__(
        self,
        num_heads,
        key_size,
        model_size=128,
        name="decoder",
        eas_training=False,
        key_chunk_size=100,
        query_chunk_size=100,
        aux_info=None,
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

        self.aux_info_type = aux_info

    def __call__(
        self,
        observation: Union[TSPObservation, CVRPObservation],
        embeddings: Array,
        aux_info: Array,
    ) -> Array:
        context = self.get_context(observation, embeddings)  # [1, 3*128=384,]

        if self.eas_training:
            context = jax.lax.stop_gradient(context)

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

        attention_mask = jnp.expand_dims(observation.action_mask, (0, 1))
        context = mha(
            query=context,
            key=embeddings,
            value=embeddings,
            mask=self.get_transformed_attention_mask(attention_mask),
        )  # --> [128]

        if self.aux_info_type in ["log_dist", "bias", "adapt_bias"]:
            aux_term = aux_info[observation.position, :]

        attn_logits = (
            embeddings @ context.squeeze() / jnp.sqrt(self.model_size)
        )  # --> [num_cities/items]

        attn_logits = 10 * jnp.tanh(attn_logits + aux_term)  # clip to [-10,10]

        return attn_logits
