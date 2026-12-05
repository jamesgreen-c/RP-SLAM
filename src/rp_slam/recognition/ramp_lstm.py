"""RAMP chain messages with an internal LSTM carry in each direction.

Place beside ramp.py in src/rp_slam/recognition. Observation recognition,
Gaussian message combination, free energy and training are unchanged.
The deterministic (cell, hidden) carries are reset for each directional pass;
they are network state, not additional probabilistic latent variables.
"""

import flax.linen as nn
import jax.numpy as jnp

from jax import Array, lax, vmap
from jax.tree_util import tree_map

from src.distributions import GaussianNatParam
from src.rp_slam.recognition.base import BaseRAMP
from src.rp_slam.recognition.rpm import GaussianRecognition, INITIALIZER


class LSTMGaussianRecognition(GaussianRecognition):
    """Apply a Gaussian head to h from network=nn.LSTMCell(features=...).

    Inherits the GaussianRecognition configuration, including constant_cov.
    Takes one input and an optional (c, h) carry; returns (factor, (c, h)).
    Omitting the carry supplies zeros, allowing BaseRAMP.init to be reused.
    """

    network: nn.LSTMCell
    post_network: nn.Module | None = None

    @nn.compact
    def __call__(self, x: Array, carry=None):
        features = self.encode(x)
        if carry is None:
            zero = jnp.zeros(
                features.shape[:-1] + (self.network.features,),
                dtype=features.dtype,
            )
            carry = (zero, zero)

        carry, x = self.network(carry, features)

        if self.post_network is not None:
            x = self.post_network(x)

        if self.constant_cov:
            mean_dim = self.dist_map.latent_dim
            cov_dim = self.dist_map.input_dim - mean_dim
            cov_flat = self.variable('params', 'cov', jnp.zeros, (cov_dim,))
            x = nn.Dense(mean_dim, kernel_init=INITIALIZER)(x)
            x = jnp.concatenate((x, cov_flat.value))
            
        else:
            x = nn.Dense(
                self.dist_map.input_dim,
                kernel_init=self.kernel_init,
                bias_init=self.bias_init,
            )(x)

        return self.dist_map(x), carry


class RAMPLSTM(BaseRAMP):
    """RAMPSSM with independent forward/backward LSTM message networks.

    Shares initialization, observation processing and message assembly via BaseRAMP.
    Only message application and the scan carry differ. Each sequence has its
    own (c, h) state; neither direction receives the other direction's state.
    """

    def __init__(
        self,
        latent_dim: int,
        recognition,
        message_network: LSTMGaussianRecognition,
        action_conditioned: bool = False,
    ):
        if not isinstance(message_network, LSTMGaussianRecognition):
            raise TypeError('message_network must be LSTMGaussianRecognition.')
        super().__init__(latent_dim, recognition, message_network, action_conditioned)

    def _message(self, params, ratio: GaussianNatParam, carry, action=None):
        rows, cols = jnp.tril_indices(self.latent_dim)
        pwm = ratio.params['pwm']
        p = ratio.params['p'][..., rows, cols]
        feats = (pwm, p, action) if self.action_conditioned else (pwm, p)
        features = jnp.concatenate(feats, axis=-1)
        return vmap(lambda x, state: self.message_network.apply(params, x, state))(
            features, carry
        )

    def _pass(self, params, local, reverse=False, actions: Array | None = None):
        zero = tree_map(lambda x: jnp.zeros_like(x[:, 0]), local)

        # A single node has no incoming chain messages.
        if local.params['pwm'].shape[1] == 1:
            return tree_map(lambda x: x[:, None], zero)

        source_slice = slice(1, None) if reverse else slice(None, -1)
        sites = tree_map(lambda x: jnp.swapaxes(x[:, source_slice], 0, 1), local)
        actions = None if actions is None else jnp.swapaxes(actions, 0, 1)

        hidden = jnp.zeros(
            (zero.params['pwm'].shape[0], self.message_network.network.features),
            dtype=zero.params['pwm'].dtype,
        )

        def step(state, inputs):
            incoming, carry = state
            site, action = inputs
            outgoing, carry = self._message(params, incoming + site, carry, action)
            return (outgoing, carry), outgoing

        _, outgoing = lax.scan(
            step, (zero, (hidden, hidden)), (sites, actions), reverse=reverse
        )
        outgoing = tree_map(lambda x: jnp.swapaxes(x, 0, 1), outgoing)

        def pad(message, empty):
            parts = (message, empty[:, None]) if reverse else (empty[:, None], message)
            return jnp.concatenate(parts, axis=1)

        return tree_map(pad, outgoing, zero)
