"""Compare saved KRR validation performance across models, datasets and dimensions."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from src import datasets


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--K", type=int, default=3)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--data-seed", type=int, default=0)
parser.add_argument("--D", type=int, default=16, help="Latent dimension for the dataset/example bar charts.")
parser.add_argument("--dims", nargs="+", type=int, default=(2, 4, 6, 8, 10, 12, 14, 16))
parser.add_argument("--iterations", type=int, default=2500)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--prior-lr", type=float, default=5e-5)
parser.add_argument("--rec-lr", type=float, default=5e-5)
parser.add_argument("--dec-lr", type=float, default=5e-5)
parser.add_argument("--window", type=int, default=5)
parser.add_argument("--example-series", type=int, default=0)
args = parser.parse_args()
if args.K < 1 or min(args.D, *args.dims) < 1:
    parser.error("--K and latent dimensions must be positive.")
if args.example_series < 0:
    parser.error("--example-series must be nonnegative.")

DATASETS = ("sensor", "greyscale", "corrupted", "uninformative")
KERNELS = ("ekf", "svae", "rpssm", "ramp", "ramp-lstm", "ramp-lstm-residual")
LABELS = {
    "ekf": "EKF",
    "svae": "LDS-SVAE",
    "rpssm": "RPSSM",
    "ramp": "RAMPSSM",
    "ramp-lstm": "RAMPLSTM + MLP",
    "ramp-lstm-residual": "RAMPLSTM + ResidualMLP",
}
COLORS = dict(zip(KERNELS, (
    "#8c71af", "#d98c4a", "#245c86", "#2a9d8f", "#c45b72", "#7b8738",
)))
TITLES = dict(sensor="Sensor observations", greyscale="Greyscale images",
              corrupted="Corrupted images", uninformative="Uninformative images")
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "text.color": "#26364b", "axes.labelcolor": "#26364b",
    "axes.edgecolor": "#b6c1cc", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": "#e7ebef", "grid.linewidth": 0.7,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 250,
})
root = args.root.expanduser().resolve()
dimensions = sorted(set(args.dims))
all_dimensions = sorted(set(dimensions + [args.D]))
output = root / "results" / "analysis" / (
    f"iter={args.iterations},B={args.batch_size},lr={args.prior_lr}-{args.rec_lr}-{args.dec_lr},"
    f"seeds={args.seed}-{args.seed + args.K - 1},data-seed={args.data_seed},window={args.window},"
    f"D={args.D},dims={'-'.join(map(str, dimensions))}"
)


def save(fig, filename):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{filename}.{extension}", bbox_inches="tight")
    plt.close(fig)


def legend(fig):
    fig.legend([Patch(facecolor=COLORS[k]) for k in KERNELS],
               [LABELS[k] for k in KERNELS], ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 0.955), fontsize=11)


# Numeric fields only: analysis does not load model parameters or refit regressors.
rows = []
values = {}
for dataset in DATASETS:
    for kernel in KERNELS:
        for D in all_dimensions:
            samples = []
            for seed in range(args.seed, args.seed + args.K):
                name = (f"{kernel},D={D},iter={args.iterations},B={args.batch_size},"
                        f"lr={args.prior_lr}-{args.rec_lr}-{args.dec_lr},"
                        f"seed={seed},data-seed={args.data_seed}")
                folder = root / "results" / dataset / name
                if not (folder / "result.npz").is_file() or not (folder / "evaluation.npz").is_file():
                    raise FileNotFoundError(f"Training result and evaluation required in {folder}")
                with np.load(folder / "result.npz", allow_pickle=False) as result:
                    seconds = float(result["run_seconds"])
                with np.load(folder / "evaluation.npz", allow_pickle=False) as evaluation:
                    score = float(evaluation["val_r2"])
                    if int(evaluation["window"]) != args.window:
                        raise ValueError(f"KRR window differs from --window in {folder}")
                if not np.isfinite(score) or not np.isfinite(seconds) or seconds <= 0:
                    raise ValueError(f"Finite R² and positive training time required in {folder}")
                samples.append((score, seconds, score / seconds))
                rows.append(dict(dataset=dataset, kernel=kernel, D=D, seed=seed,
                                 val_r2=score, training_seconds=seconds,
                                 r2_per_second=score / seconds))
            values[dataset, kernel, D] = np.asarray(samples)

output.mkdir(parents=True, exist_ok=True)
with (output / "seed_results.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary = []
for (dataset, kernel, D), samples in values.items():
    entry = dict(dataset=dataset, kernel=kernel, D=D, n=len(samples))
    for column, metric in enumerate(("val_r2", "training_seconds", "r2_per_second")):
        entry[metric + "_mean"] = samples[:, column].mean()
        entry[metric + "_sd"] = samples[:, column].std(ddof=0)
    summary.append(entry)
with (output / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

# Paper-style comparison: raw examples beside bars, at a fixed latent dimension.
fig = plt.figure(figsize=(14, 7.5))
outer = fig.add_gridspec(2, 2, left=0.05, right=0.98, bottom=0.09, top=0.83,
                        hspace=0.5, wspace=0.28)
for index, dataset_name in enumerate(DATASETS):
    card = outer[index // 2, index % 2].subgridspec(1, 2, width_ratios=(1, 1.8), wspace=0.28)
    dataset = datasets.load_dataset(dataset_name, args.data_seed)
    example = np.asarray(dataset.train_data[0][args.example_series])
    if dataset_name == "sensor":
        ax = fig.add_subplot(card[0])
        for channel in range(example.shape[-1]):
            ax.plot(example[:, channel], lw=0.8, alpha=0.85)
        ax.set(title="Raw sensor traces", xlabel="Time index", ylabel="Observation")
        ax.tick_params(labelsize=9)
    else:
        thumbnails = card[0].subgridspec(3, 1, hspace=0.12)
        times = np.linspace(0, len(example) - 1, 3, dtype=int)
        for j, time in enumerate(times):
            ax = fig.add_subplot(thumbnails[j])
            frame = example[time]
            if frame.ndim == 3 and frame.shape[-1] == 1:
                frame = frame[..., 0]
            ax.imshow(frame, cmap="gray", vmin=0, vmax=1)
            ax.set_axis_off()
            ax.text(1.02, 0.5, f"t={time}", transform=ax.transAxes, va="center", fontsize=8)
    del dataset
    ax = fig.add_subplot(card[1])
    samples = [values[dataset_name, kernel, args.D][:, 0] for kernel in KERNELS]
    means = np.array([sample.mean() for sample in samples])
    deviations = np.array([sample.std(ddof=0) for sample in samples])
    ax.bar(np.arange(len(KERNELS)), means, yerr=deviations, color=[COLORS[k] for k in KERNELS],
           width=0.64, capsize=3, error_kw=dict(lw=1, ecolor="#354256"))
    offsets = np.linspace(-0.12, 0.12, args.K) if args.K > 1 else np.array([0.0])
    for j, sample in enumerate(samples):
        ax.scatter(j + offsets, sample, s=16, c="#26364b", edgecolors="white", lw=0.5, zorder=4)
    ax.axhline(0, color="#aab4bf", lw=0.8)
    ax.set_xticks(
        np.arange(len(KERNELS)),
        [LABELS[k] for k in KERNELS],
        rotation=30, ha="right", fontsize=8,
    )
    ax.set(title=TITLES[dataset_name], ylabel=r"Validation KRR $R^2$")
    ax.margins(y=0.18)
    # A shared range keeps bar heights comparable without hiding negative scores.
    all_scores = np.concatenate([values[d, k, args.D][:, 0] for d in DATASETS for k in KERNELS])
    span = max(0.1, all_scores.max() - min(0, all_scores.min()))
    ax.set_ylim(min(0, all_scores.min()) - 0.12 * span, max(1, all_scores.max() + 0.12 * span))
fig.suptitle(f"Latent recovery across datasets  |  D = {args.D}", fontsize=19, y=0.99)
legend(fig)
fig.text(0.5, 0.015, f"Bars: seed means · error bars: ±1 SD · dots: individual seeds (n={args.K})",
         ha="center", fontsize=10)
save(fig, f"dataset_comparison_D{args.D}")


def dimension_plot(column, ylabel, title, filename):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.subplots_adjust(top=0.84, bottom=0.11, hspace=0.38, wspace=0.3)
    for dataset, ax in zip(DATASETS, axes.ravel()):
        for kernel in KERNELS:
            means = np.array([values[dataset, kernel, D][:, column].mean() for D in dimensions])
            deviations = np.array([values[dataset, kernel, D][:, column].std(ddof=0) for D in dimensions])
            ax.plot(dimensions, means, marker="o", ms=4, lw=1.8, color=COLORS[kernel])
            ax.fill_between(dimensions, means - deviations, means + deviations,
                            color=COLORS[kernel], alpha=0.13, linewidth=0)
        ax.axhline(0, color="#aab4bf", lw=0.7)
        ax.set(title=TITLES[dataset], xlabel="Latent dimension", ylabel=ylabel)
        ax.set_xticks(dimensions)
        if column == 2:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    fig.suptitle(title, fontsize=18, y=0.99)
    legend(fig)
    fig.text(0.5, 0.025, f"Lines: seed means · shading: ±1 SD (n={args.K})", ha="center", fontsize=10)
    save(fig, filename)


dimension_plot(0, r"Validation KRR $R^2$", "Latent recovery versus representation dimension", "r2_vs_dimension")
dimension_plot(2, r"Validation $R^2$ / training second", "Performance per unit training time", "r2_per_second_vs_dimension")
print(f"Saved PNG/PDF figures and seed/summary CSVs to: {output}")
print("Metric: validation-selected KRR R². Runtime: saved progress-bar training time; excludes KRR evaluation.")
