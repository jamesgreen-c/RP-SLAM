"""Dynamax filtering and smoothing for Gaussian recognition factors.

Each factor mean is a pseudo-observation with its covariance as observation
noise and an identity emission matrix. Dynamics are z_{t+1}=A z_t+b+noise.
Inputs describe one sequence; callers can vmap over the batch dimension.
"""

import jax.numpy as jnp
from jax import vmap, jacfwd

from dynamax.nonlinear_gaussian_ssm import extended_kalman_smoother
from dynamax.nonlinear_gaussian_ssm.inference_ekf import ParamsNLGSSM
from dynamax.utils.utils import symmetrize, psd_solve

from src.distributions import LGChainDistParam, GaussianDistParam
from src.utils.math import inv_quad_form


def _nlgssm_params(prior, factors, dyn, actions = None):
    """Build an non-linear Gaussian Dynamax model.

    factors has mean=(T,D), cov=(T,D,D). The prior supplies m1, Q1, A, Q, b.
    A vector bias is shared across time by Dynamax.
    """

    bias = prior.params["b"]
    A = prior.params["A"]

    if prior.action_conditioned:
        B = prior.params["B"]
        dynamics = lambda z, u: A @ z + B @ u + bias + dyn(jnp.concatenate(z, u))
        emission = lambda z, u: z

    else:
        dynamics = lambda z: A @ z + bias + dyn(z)
        emission = lambda z: z

    return ParamsNLGSSM(
        initial_mean=prior.params['m1'],
        initial_covariance=prior.params['Q1'],
        dynamics_function=dynamics,
        dynamics_covariance=prior.params['Q'],
        emission_function=emission,
        emission_covariance=factors.params['cov'],
    )


def _calculate_cross_covs(prior, output, dyn, actions = None):

    bias = prior.params["b"]
    A = prior.params["A"]
    Q = prior.params["Q"]

    filtered_means = output.filtered_means
    filtered_covs = symmetrize(output.filtered_covariances)
    smoothed_covs = symmetrize(output.smoothed_covariances)

    if prior.action_conditioned:
        B = prior.params["B"]
        dynamics = lambda z, u: A @ z + B @ u + bias + dyn(jnp.concatenate(z, u))
        transition_jacobian = jacfwd(dynamics, argnums=0)
        jacobians = vmap(transition_jacobian)(filtered_means[:-1], actions)

    else:
        dynamics = lambda z: A @ z + bias + dyn(z)
        transition_jacobian = jacfwd(dynamics, argnums=0)
        jacobians = vmap(transition_jacobian)(filtered_means[:-1])

    def lag_covariance(J, P_filtered, P_next_smoothed):
        JP = J @ P_filtered
        P_next_predicted = Q + JP @ J.T
        gain_transpose = psd_solve(P_next_predicted, JP)
        return P_next_smoothed @ gain_transpose

    cross_covs = vmap(lag_covariance)(jacobians, filtered_covs[:-1], smoothed_covs[1:])
    return smoothed_covs, cross_covs

def ekf_smoother(prior, factors, dyn, actions=None):
    """Return (LGChainDistParam posterior).

    The smoothing chain has means=(T,D), covs=(T,D,D), and
    cross_covs=(T-1,D,D), oriented as Cov(z_{t+1},z_t).
    Filtered marginals reuse the forward output from Dynamax's smoother.
    """

    params = _nlgssm_params(prior, factors, dyn, actions)
    inputs = None if actions is None else jnp.pad(actions, ((0, 1), (0, 0)))
    output = extended_kalman_smoother(params, factors.params['mean'], inputs=inputs)

    smoothed_covs, cross_covs = _calculate_cross_covs(prior, output, dyn, actions)

    posterior = LGChainDistParam(
        means=output.smoothed_means,
        covs=smoothed_covs,
        cross_covs=cross_covs,
    )
    return posterior
