import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from itertools import product

from src.utils.printing import ctext


parser = argparse.ArgumentParser()
parser.add_argument("--i", type=int, default=-1)
parser.add_argument("--K", type=int, default=3)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--data-seed", type=int, default=0)
# parser.add_argument("--iterations", type=int, default=2500)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--prior-lr", type=float, default=5e-5)
parser.add_argument("--rec-lr", type=float, default=5e-5)
parser.add_argument("--dec-lr", type=float, default=5e-5)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--evaluate", action="store_true")
parser.add_argument("--window", type=int, default=5)
parser.add_argument("--debug", action="store_true")
parser.add_argument("--no-debug", dest="debug", action="store_false")
parser.set_defaults(debug=False)
args = parser.parse_args()

ROOT = args.root.expanduser().resolve()
EXPERIMENT = Path(__file__).resolve().with_name("experiment.py")
EVALUATE = Path(__file__).resolve().with_name("evaluate.py")
DS = (2, 4, 6, 8, 10, 12, 14, 16)
DATASETS = ("sensor", "greyscale", "corrupted", "uninformative")
KERNELS = ("rpssm", "ramp", "ramp-lstm", "ramp-lstm-residual", "svae", "ekf")


def iterations_for_dim(D):
    return 12500 if D <= 8 else 25000


def results_exist(D, dataset, kernel, iterations, seed):
    experiment_name = (
        f"{kernel},D={D},iter={iterations},B={args.batch_size},"
        f"lr={args.prior_lr}-{args.rec_lr}-{args.dec_lr},"
        f"seed={seed},data-seed={args.data_seed}"
    )
    return (ROOT / "results" / dataset / experiment_name / "result.npz").is_file()


def run_command(command):
    printable_command = " ".join(shlex.quote(part) for part in command)
    print("\nExecuting:", ctext(printable_command, "green"))
    subprocess.run(command, check=True)


combination = list(product(
    DS,
    DATASETS,
    KERNELS,
    range(args.seed, args.seed + args.K),
))
print(f"Number of experiments: {len(combination)}")

if args.i != -1 and not (0 <= args.i < len(combination)):
    raise ValueError(f"--i must be in [0, {len(combination) - 1}] or -1, got {args.i}")

indices = range(len(combination)) if args.i == -1 else [args.i]

for j in indices:
    D, dataset, kernel, seed = combination[j]
    iterations = iterations_for_dim(D)

    if results_exist(D, dataset, kernel, iterations, seed):
        print(ctext(f"Skipping (already run): dataset={dataset}, kernel={kernel}, D={D}, seed={seed}", "yellow"))

    command = [
        sys.executable, str(EXPERIMENT),
        "--D", str(D),
        "--dataset", dataset,
        "--kernel", kernel,
        "--seed", str(seed),
        "--data-seed", str(args.data_seed),
        "--iterations", str(iterations),
        "--batch-size", str(args.batch_size),
        "--prior-lr", str(args.prior_lr),
        "--rec-lr", str(args.rec_lr),
        "--dec-lr", str(args.dec_lr),
        "--root", str(ROOT),
    ]
    
    if args.debug:
        command.append("--debug")

    if not results_exist(D, dataset, kernel, iterations, seed):
        run_command(command)

    if args.evaluate:
        evaluation_command = [
            sys.executable, str(EVALUATE), 
            *command[2:],
            "--K", "1", 
            "--window", str(args.window)
        ]
        run_command(evaluation_command)
