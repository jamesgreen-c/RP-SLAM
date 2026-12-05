"""Gaussian RAMP chain with memoryless message transformations."""

import jax.numpy as jnp
from jax import Array, lax, vmap
from jax.tree_util import tree_map

from src.distributions import GaussianNatParam
from src.rp_slam.recognition.base import BaseRAMP


class RAMPSSM(BaseRAMP):
    """Standard belief-to-belief RAMP chain messages."""

    def _message(self, params, ratio: GaussianNatParam, action: Array | None = None):
        """
        Encode a batch of cavity ratios and apply the existing Gaussian head.

        The prior is implicit and fixed. The cavity belief is prior + ratio.
        Only the precision's lower triangle is needed because it is symmetric.
        DistMap acts on one example, hence the vmap over the batch.

        Parameters
        ----------
        params: Parameters of one directed message network.
        ratio:  Cavity ratio with pwm=(B,N), p=(B,N,N).

        Returns
        -------
        output: Outgoing ratios with pwm=(B,N), p=(B,N,N). 
                    The intermediate network features have shape (B,F).
        """
        rows, cols = jnp.tril_indices(self.latent_dim)

        pwm = ratio.params["pwm"]
        p = ratio.params['p'][..., rows, cols]
        feats = (pwm, p, action) if self.action_conditioned else (pwm, p) 
        features = jnp.concatenate(feats, axis=-1)
        return vmap(lambda x: self.message_network.apply(params, x))(features)


    def _pass(self, params, local, reverse=False, actions: Array | None = None) -> GaussianNatParam:
        """
        Send messages along the chain without feeding a message back to its sender.

        At each source node the cavity is its observation ratio plus the message
        from the other side. The destination's message is excluded.

        Parameters
        ----------
        params:   Parameters of the forward or backward message network.
        local:    Summed observation ratios with pwm=(B,T,N), p=(B,T,N,N).
        reverse:  False for a forward scan, True for a backward scan.

        Returns
        -------
        output: GaussianNatParam
            Incoming chain ratios at their destination nodes, with pwm=(B,T,N), p=(B,T,N,N).
            The first time is zero for a forward pass.
            The last time is zero for a backward pass.
        """
        zero = tree_map(lambda x: jnp.zeros_like(x[:, 0]), local)

        # a single node has no incoming chain messages.
        if local.params["pwm"].shape[1] == 1:
            return tree_map(lambda x: x[:, None], zero)

        source_slice = slice(1, None) if reverse else slice(None, -1)
        sites = tree_map(lambda x: jnp.swapaxes(x[:, source_slice], 0, 1), local)
        actions = None if actions is None else jnp.swapaxes(actions, 0, 1)

        def step(incoming, inputs):
            site, action = inputs
            outgoing = self._message(params, incoming + site, action)
            return outgoing, outgoing

        _, outgoing = lax.scan(step, zero, (sites, actions), reverse=reverse)
        outgoing = tree_map(lambda x: jnp.swapaxes(x, 0, 1), outgoing)

        def pad(message, empty):
            parts = ((message, empty[:, None]) if reverse else (empty[:, None], message))
            return jnp.concatenate(parts, axis=1)

        return tree_map(pad, outgoing, zero)

