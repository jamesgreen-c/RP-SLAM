import flax.linen as nn

import jax.numpy as jnp
from jax import Array
from typing import Sequence


class MLP(nn.Module):
    """Simple MLP with no final Dense layer."""
    features : Sequence[int]

    @nn.compact
    def __call__(self, x: Array) -> Array:
        for feat in self.features:
            x = nn.Dense(feat)(x)
            x = nn.relu(x)
        return x


class TanhMLP(nn.Module):
    """Simple MLP with tanh activation and no final Dense layer."""
    features : Sequence[int]

    @nn.compact
    def __call__(self, x: Array) -> Array:
        for feat in self.features:
            x = nn.Dense(feat)(x)
            # x = nn.LayerNorm()(x)
            x = nn.tanh(x)
        return x


# class ResidualMLP(nn.Module):
#     """Gated residual hidden layers; GaussianRecognition supplies the output head.

#     Each layer computes skip(x) + sigmoid(gate(x)) * silu(dense(x)).
#     The skip is identity when widths match, otherwise a learned projection.
#     Gates start near sigmoid(-2) = 0.12 and learn input-dependent corrections.
#     There is no recurrent carry, dropout, or final distributional Dense layer.
#     """
#     features: Sequence[int]
#     gate_bias: float = -2.0

#     @nn.compact
#     def __call__(self, x: Array) -> Array:

#         for i, feat in enumerate(self.features):
            
#             residual = x

#             if x.shape[-1] != feat:
#                 residual = nn.Dense(feat, use_bias=False, name=f"skip_{i}")(x)

#             hidden = nn.Dense(feat, name=f"dense_{i}")(x)
#             # hidden = nn.LayerNorm(name=f"norm_{i}")(hidden)

#             update = nn.silu(hidden)
#             gate = nn.sigmoid(nn.Dense(
#                 feat,
#                 kernel_init=nn.initializers.zeros_init(),
#                 bias_init=nn.initializers.constant(self.gate_bias),
#                 name=f"gate_{i}",
#             )(hidden))

#             x = residual + gate * update

#         return x


class ResidualMLP(nn.Module):
    """Gated residual hidden layers; GaussianRecognition supplies the output head.

    Each layer computes skip(x) + sigmoid(gate(x)) * silu(dense(x)).
    The skip is identity when widths match, otherwise a learned projection.
    Gates start near sigmoid(-2) = 0.12 and learn input-dependent corrections.
    There is no recurrent carry, dropout, or final distributional Dense layer.
    """
    features: Sequence[int]
    gate_bias: float = -2.0

    @nn.compact
    def __call__(self, x: Array) -> Array:

        for i, feat in enumerate(self.features):
            
            residual = x

            if x.shape[-1] != feat:
                residual = nn.Dense(feat, use_bias=False, name=f"skip_{i}")(x)

            update = nn.silu(nn.Dense(feat, name=f"dense_{i}")(x))
            gate = nn.sigmoid(nn.Dense(
                feat,
                kernel_init=nn.initializers.zeros_init(),
                bias_init=nn.initializers.constant(self.gate_bias),
                name=f"gate_{i}",
            )(x))
            x = residual + gate * update

        return x
    

class CNN(nn.Module):
    """Simple CNN with no final Dense layer."""
    cnn_features : Sequence[dict]

    @nn.compact
    def __call__(self, x: Array) -> Array:
        for feat in self.cnn_features:
            x = nn.Conv(**feat)(x)
            x = nn.relu(x)
        return x.flatten()


class DenseCNN(nn.Module):
    """ CNN with optional fully connected layers and no output layer. """
    cnn_features: Sequence[dict]
    mlp_features: Sequence[int] = ()

    @nn.compact
    def __call__(self, x: Array) -> Array:

        # dm_control returns uint8 pixels
        # x = x.astype(jnp.float32) / 255.0

        for feat in self.cnn_features:
            x = nn.Conv(**feat)(x)
            x = nn.relu(x)

        x = x.reshape(-1)

        for feat in self.mlp_features:
            x = nn.Dense(feat)(x)
            x = nn.relu(x)

        return x