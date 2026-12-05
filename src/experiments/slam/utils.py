import pickle
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

from src.rp_slam.training import Trainer as RPTrainer
from src.svae_slam.training import Trainer as SVAETrainer
from src.experiments.slam.setup import setup


def save_parameters(trainer, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(jax.device_get(trainer.params), f)


def load_trainer(
    path,
    kernel,
    obs_dim,
    dataset="sensor",
    latent_dim=16,
    batch_size=32,
    num_iter=2500,
    seed=1234,
    prior_lr=5e-5,
    rec_lr=5e-5,
    dec_lr=5e-5,
):
    CONFIG, MODEL_FE = setup(
        kernel=kernel, dataset=dataset, obs_dim=obs_dim, latent_dim=latent_dim,
        batch_size=batch_size, num_iter=num_iter, seed=seed,
        prior_lr=prior_lr, rec_lr=rec_lr, dec_lr=dec_lr,
    )
    Trainer = SVAETrainer if kernel in ("svae", "ekf") else RPTrainer
    trainer = Trainer(model=MODEL_FE, config=CONFIG)

    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as saved:
            params = saved["params"].item()
    else:
        with path.open("rb") as f:
            params = pickle.load(f)
    trainer.params = jax.tree_util.tree_map(jnp.asarray, params)
    MODEL_FE.configure(CONFIG)
    return trainer
