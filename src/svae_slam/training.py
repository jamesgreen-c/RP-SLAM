
import optax

import jax
import jax.random as jr
import numpy as np

from tqdm import tqdm
from typing import Callable

from jax import Array
from jax.random import PRNGKey

from src.rp_slam.free_energy import rpm_fe
from src.distributions import AllParams
from src.utils.linreg import linear_r2
from src.rp_slam.config import Config
from src.utils.math import scale_sv, clip_sv
from src.rp_slam.free_energy import ramp_fe


EPS = 1e-3


class Trainer:
    params: AllParams
    opt_states: dict[str, optax.OptState]
    opts: dict[str, optax.GradientTransformation]
    itr: int

    def __init__(
            self,
            model: ramp_fe.ConstrainedIVFreeEnergy | rpm_fe.ConstrainedIVFreeEnergy,
            config: Config,
            logger: Callable = lambda *x: {}
    ):
        
        self.model = model
        self.config = config
        self.logger = logger
        self.itr = 0
        self.r2_history = []

    def train_step(
            self,
            key: jr.PRNGKey,
            itr: int,
            params: AllParams,
            opt_states: dict[str, optax.OptState],
            data: tuple[Array, ...] | Array,
            actions: Array | None = None
    ) -> tuple[AllParams, dict[str, optax.OptState], Array]: 
        model_params, model_opt_states, model_loss = self._update_model(
            key,
            itr,
            params,
            opt_states,
            data,
            actions
        )
        new_params = {**params, **model_params}
        new_opt_states = {**opt_states, **model_opt_states}
        return new_params, new_opt_states, model_loss
    
    def fit(
            self, 
            data: tuple[Array, ...] | Array, 
            actions: Array | None = None,
            use_pbar: bool = True, 
            y: Array | None = None
        ) -> None:
        """Fit observation sequences; optionally record latent regression R²."""
        data = self.model.model._data(data)
        actions = self.model.model._actions(actions, data)

        key, init_key = jr.split(jr.PRNGKey(self.config.seed))
        self.params, self.opt_states, self.opts = self.init(init_key, data, actions)

        train_step = jax.jit(self.train_step) if self.config.jit else self.train_step

        # Run model training.
        self.loss_tot = []
        self.r2_history = []

        pbar = tqdm(range(self.config.num_iter), disable=not(use_pbar), desc="Training")
        for self.itr in pbar:
            key, batch_key, train_key = jr.split(key, 3)

            if self.config.batch_size == data[0].shape[0]:
                if self.itr == 0:
                    jax.debug.print('using entire dataset')
                batch_indices = np.arange(self.config.batch_size)
            else:
                batch_indices = jr.randint(batch_key, (self.config.batch_size,), 0, data[0].shape[0])
            batch = [d[batch_indices] for d in data]
            batch_actions = None if actions is None else actions[batch_indices]

            self.params, self.opt_states, loss = train_step(
                train_key, self.itr, self.params, self.opt_states, batch, batch_actions
            )
            self._stabilise_params()
            
            self.loss_tot.append(loss)
            pbar.set_postfix(loss=float(loss))

            if y is not None and self.itr % 100 == 0:
                _posterior = self.apply(data, actions=actions)
                name = 'mean' if 'mean' in _posterior.params else 'means'
                x = _posterior.params[name]
                r2 = linear_r2(x, y)
                self.r2_history.append(r2)

        return float(pbar.format_dict["elapsed"])

    def init(self, key: PRNGKey, data: tuple[Array, ...] | Array, actions: Array | None = None):
        """Initialise model parameters and optimiser states from observations."""
        params, opt_states, opts = self.model.init(
            key, 
            data,
            self.config,
            actions=actions
        )
        return params, opt_states, opts
    
    def _update_model(self, key: jr.PRNGKey, itr: int, params, opt_states, data, actions=None):
        """Update prior/message and recognition parameters using the model loss."""

        beta = self.config.beta_schedule(itr)
        (loss, aux), grads = jax.value_and_grad(self.model.loss, has_aux=True)(params,
                                                                               key,
                                                                               data,
                                                                               actions=actions,
                                                                               beta=beta)

        new_params = {}
        new_opt_states = {}

        for name in self.params.keys():
            updates, new_opt_states[name] = self.opts[name].update(grads[name], opt_states[name], params[name])
            new_params[name] = optax.apply_updates(params[name], updates)
        return new_params, new_opt_states, loss


    def apply(self, data: tuple[Array, ...] | Array, actions: Array | None = None):
        """Return the model's smoothing posterior for observation sequences.

        RAMP-SVAE returns GaussianDistParam node marginals (mean, cov).
        SVAE returns LGChainDistParam (means, covs, cross_covs).
        EKF returns LGChainDistParam (means, covs, cross_covs).
        """

        # for the EKF
        if "dyn" in self.params:
            return self.model.apply(
                self.params["prior"], 
                self.params["dyn"],
                self.params["rec"], 
                data,
                actions
            )

        # otherwise
        return self.model.apply(
            self.params["prior"], 
            self.params["rec"], 
            data,
            actions
        )

    def _stabilise_params(self):
        """Apply the configured singular-value constraint to RPSSM dynamics."""
        # RAMP uses bounded message heads, not an LGSSM matrix.
        if 'A' not in self.params['prior']:
            return  
        
        # TODO stabilisation would require new Q calculation so needs to go into prior? 
        if self.config.stabilise_A == 'scale':
            self.params["prior"]["A"] = scale_sv(self.params["prior"]["A"], EPS)
        elif self.config.stabilise_A == 'clip':
            self.params["prior"]["A"] = clip_sv(self.params["prior"]["A"], EPS)
    