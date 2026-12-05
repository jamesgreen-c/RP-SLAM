import argparse
from pathlib import Path
import numpy as np

import jax
jax.config.update("jax_enable_x64", True)

from src import datasets
from src.utils.krr import sweep_krr
from src.utils.window import temporal_features
from src.experiments.slam.utils import load_trainer


parser = argparse.ArgumentParser()
parser.add_argument("--K", type=int, default=3)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--data-seed", type=int, default=0)
parser.add_argument("--D", type=int, default=16)
parser.add_argument(
    "--kernel",
    choices=("rpssm", "ramp", "svae", "ekf", "ramp-lstm", "ramp-lstm-residual"),
    default="rpssm",
)
parser.add_argument(
    "--dataset", 
    choices=("linear_small", "linear_medium", "linear_large", 
            "gps", "sensor", "radar", 
            "image", "greyscale", "corrupted", "uninformative", 
            "corrupted-uninformative"), 
    default="sensor")
parser.add_argument("--iterations", type=int, default=2500)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--prior-lr", type=float, default=5e-5)
parser.add_argument("--rec-lr", type=float, default=5e-5)
parser.add_argument("--dec-lr", type=float, default=5e-5)
parser.add_argument("--window", type=int, default=5)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--debug", action="store_true")
parser.add_argument("--no-debug", dest="debug", action="store_false")
parser.set_defaults(debug=False)
args = parser.parse_args()

if args.K < 1:
    parser.error("--K must be positive.")
if args.window < 1 or args.window % 2 == 0:
    parser.error("--window must be a positive odd integer.")

# dataset
RESULTS_ROOT = args.root.expanduser().resolve() / "results" / args.dataset
DATASET = datasets.load_dataset(args.dataset, args.data_seed).standardized_data
N, T = DATASET.train_data[0].shape[:2]
OBS_DIM = DATASET.train_data[0].reshape(N, T, -1).shape[-1]

# kernel grid search
sigma_range = np.arange(1, 10, 0.1)
image = args.dataset in ("image", "greyscale", "corrupted", "uninformative", "corrupted-uninformative")
lambda_range = np.arange(0.0001, 1, 0.01) if image else np.arange(0.0001, 0.1, 0.005)

# run KRR over seeds
for seed in range(args.seed, args.seed + args.K):
    experiment_name = (
        f"{args.kernel},D={args.D},iter={args.iterations},B={args.batch_size},"
        f"lr={args.prior_lr}-{args.rec_lr}-{args.dec_lr},"
        f"seed={seed},data-seed={args.data_seed}"
    )

    DIRPATH = RESULTS_ROOT / experiment_name
    trainer = load_trainer(
        DIRPATH / "result.npz",
        kernel=args.kernel, dataset=args.dataset, obs_dim=OBS_DIM,
        latent_dim=args.D, batch_size=args.batch_size, num_iter=args.iterations,
        seed=seed, prior_lr=args.prior_lr, rec_lr=args.rec_lr, dec_lr=args.dec_lr,
    )
    trainer.config.jit = not args.debug

    # use temporal features to improve KRR
    train_posterior = trainer.apply(DATASET.train_data).params
    val_posterior = trainer.apply(DATASET.val_data).params
    name = "means" if "means" in train_posterior else "mean"
    x = temporal_features(train_posterior[name], args.window)
    val_x = temporal_features(val_posterior[name], args.window)

    # perform grid search
    krr, scores = sweep_krr(
        x, DATASET.train_states[..., :2],
        val_x, DATASET.val_states[..., :2],
        sigma_range, lambda_range, batch_frac=0.2,
    )
    predictions = krr.predict(val_x)

    # save output
    output = DIRPATH / "evaluation.npz"
    np.savez_compressed(
        output,
        scores=np.asarray(scores),
        sigma_range=sigma_range,
        lambda_range=lambda_range,
        best_sigma=krr.params["sigma"],
        best_lambda=krr.params["lambda"],
        val_r2=np.nanmax(scores),
        predictions=np.asarray(predictions),
        truth=np.asarray(DATASET.val_states[..., :2]),
        seed=seed,
        window=args.window,
    )
    print(f"Seed: {seed}, validation R^2 = {np.nanmax(scores):.6f}; saved: {output}", flush=True)
    del trainer, train_posterior, val_posterior, x, val_x, krr, predictions
    jax.clear_caches()
