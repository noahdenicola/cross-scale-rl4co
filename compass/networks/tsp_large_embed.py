import haiku as hk
import jax
import jax.numpy as jnp
from chex import Array

from compass.networks.efficient_mha import EfficientMultiHeadAttention
from compass.networks.tsp_large import TSPEncoder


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
        self.token_dim = token_dim

    def get_token_projection(self, token: Array) -> Array:
        proj_token = hk.Linear(self.model_size, name="token_encoder")
        return proj_token(token)

    def __call__(
        self,
        problem: Array,
        token: Array,
        tokenized: bool = False,
    ) -> Array:

        x = self.get_problem_projection(problem)  # (num_cites, 128)

        if tokenized:
            repeated_token = jnp.repeat(
                jnp.expand_dims(self.get_token_projection(token), axis=0),
                repeats=problem.shape[0],
                axis=0,
            )

            x = x + repeated_token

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

        return x  # (num_cites, 128) if tokenized
