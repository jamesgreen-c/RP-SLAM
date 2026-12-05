import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np

import jax
jax.config.update("jax_enable_x64", True)

from src import datasets
from src.rp_slam.training import Trainer as RPTrainer
from src.svae_slam.training import Trainer as SVAETrainer
from src.experiments.slam.setup import setup


parser = argparse.ArgumentParser()
parser.add_argument("--D", type=int, default=16)
parser.add_argument("--kernel", choices=("rpssm", "ramp", "svae", "ekf", "ramp-lstm", "ramp-lstm-residual"), default="rpssm")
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
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--data-seed", type=int, default=0)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--debug", action="store_true")
parser.add_argument("--no-debug", dest="debug", action="store_false")
parser.set_defaults(debug=False)
args = parser.parse_args()


RESULTS_ROOT = args.root.expanduser().resolve() / "results" / args.dataset
DATASET = datasets.load_dataset(args.dataset, args.data_seed).standardized_data
N, T = DATASET.train_data[0].shape[:2]
OBS_DIM = DATASET.train_data[0].reshape(N, T, -1).shape[-1]

print(f"""
========================
Configuration
    - dataset:            {args.dataset}
    - kernel:             {args.kernel}
    - latent dim:         {args.D}
    - observation shape:  {DATASET.train_data[0].shape[2:]}
    - seed:               {args.seed}
========================
""")


def experiment():
    CONFIG, MODEL_FE = setup(
        kernel=args.kernel,
        dataset=args.dataset,
        obs_dim=OBS_DIM,
        latent_dim=args.D,
        batch_size=args.batch_size,
        num_iter=args.iterations,
        prior_lr=args.prior_lr,
        rec_lr=args.rec_lr,
        dec_lr=args.dec_lr,
        seed=args.seed,
    )
    CONFIG.jit = not args.debug

    svae_like = args.kernel in ("svae", "ekf")
    Trainer = SVAETrainer if svae_like else RPTrainer
    trainer = Trainer(model=MODEL_FE, config=CONFIG)
    time_taken = trainer.fit(data=DATASET.train_data, actions=None, use_pbar=True)
    # print(time_taken)
    return time_taken, trainer, CONFIG


def _pack_object(value):
    packed = np.empty((), dtype=object)
    packed[()] = value
    return packed


if __name__ == "__main__":

    time_taken, trainer, config = experiment()
    experiment_name = (
        f"{args.kernel},D={args.D},iter={args.iterations},B={args.batch_size},"
        f"lr={args.prior_lr}-{args.rec_lr}-{args.dec_lr},"
        f"seed={args.seed},data-seed={args.data_seed}"
    )
    DIRPATH = RESULTS_ROOT / experiment_name
    DIRPATH.mkdir(parents=True, exist_ok=True)

    # the default schedule is a lambda; save its constant beta value.
    config_dict = asdict(config)
    config_dict["beta_schedule"] = config.beta_schedule(0)

    np.savez_compressed(
        DIRPATH / "result.npz",
        params=_pack_object(jax.device_get(trainer.params)),
        config=_pack_object(config_dict),
        args=_pack_object(vars(args)),
        loss_tot=np.asarray(trainer.loss_tot),
        run_seconds=time_taken,
    )
    print(f"Saved results to: {DIRPATH}", flush=True)
