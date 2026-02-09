from typing import Union

import haiku as hk
import jax
import jax.numpy as jnp
from chex import Array

from compass.environments.cvrp.types import Observation as CVRPObservation
from compass.environments.tsp.types import Observation as TSPObservation
from compass.networks.efficient_mha import EfficientMultiHeadAttention
from compass.networks.tsp_large import TSPDecoder


class AdaptationFunction(hk.Module):
    """
    Computes the adaptation bias matrix A using the formula:
    f(N, d_ij) = -a * log₂(N * d_ij)

    Where:
    - N is the problem size (number of nodes)
    - d_ij is the distance between nodes i and j
    - a is a learnable parameter initialized to 1.0
    """

    def __init__(self, init_param=0, name="adapt"):
        super().__init__(name=name)
        self.init_param = init_param

    def __call__(self, distance_matrix: jnp.ndarray) -> jnp.ndarray:
        """
        Compute the adaptation bias matrix.

        Args:
            distance_matrix: Distance matrix of shape [problem_size, problem_size]
                           where element [i,j] is the distance between nodes i and j

        Returns:
            Adaptation bias matrix of shape [problem_size, problem_size]
        """
        # Get the learnable parameter α, initialized to 1.0
        alpha = hk.get_parameter(
            "alpha", shape=(), init=hk.initializers.Constant(self.init_param)
        )

        problem_size = distance_matrix.shape[0]

        # Replace zero distances (diagonal/self-loops) with small value to avoid log(0)
        distances = jnp.where(distance_matrix == 0, 1e-9, distance_matrix)

        # Scale distances by problem size: N * d_ij
        scaled_distances = problem_size * distances

        # Compute log₂(N * d_ij) = log(N * d_ij) / log(2)
        log2_scaled = jnp.log(scaled_distances) / jnp.log(2.0)

        # Apply the adaptation function: f(N, d_ij) = -α * log₂(N * d_ij)
        adaptation_bias = -alpha * log2_scaled

        return adaptation_bias


class TSPCompatDecoder(TSPDecoder):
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
