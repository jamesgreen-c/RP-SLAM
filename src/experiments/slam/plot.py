"""Plot saved training losses and KRR evaluations; no model loading required."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--K", type=int, default=3)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--data-seed", type=int, default=0)
parser.add_argument("--D", type=int, default=16)
parser.add_argument(
    "--kernel",
    choices=("rpssm", "ramp", "svae", "ekf", "ramp-lstm", "ramp-lstm-residual"),
    default="rpssm",
)
parser.add_argument("--dataset", default="sensor")
parser.add_argument("--iterations", type=int, default=2500)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--prior-lr", type=float, default=5e-5)
parser.add_argument("--rec-lr", type=float, default=5e-5)
parser.add_argument("--dec-lr", type=float, default=5e-5)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--examples", type=int, default=3, help="Number of validation trajectories per seed.")
args = parser.parse_args()
if args.K < 1 or args.examples < 1:
    parser.error("--K and --examples must be positive.")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#27364b",
    "text.color": "#27364b",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#b8c2cc",
    "axes.grid": True,
    "grid.color": "#e6ebef",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 220,
    "pdf.fonttype": 42,
})
COLORS = ["#237f8c", "#cc6b49", "#5966a7", "#a37b24", "#46855c"]
TRUTH, PREDICTED = "#263a55", "#db7957"
root = args.root.expanduser().resolve()
prefix = (f"{args.kernel},D={args.D},iter={args.iterations},B={args.batch_size},"
          f"lr={args.prior_lr}-{args.rec_lr}-{args.dec_lr},")
output = root / "results" / args.dataset / "plots" / (
    f"{prefix}seeds={args.seed}-{args.seed + args.K - 1},data-seed={args.data_seed}"
)
output.mkdir(parents=True, exist_ok=True)


def save_figure(fig, name, folder=output):
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{extension}", bbox_inches="tight")
    plt.close(fig)


def r2(truth, predicted):
    # Pool sequences and times, separately for each coordinate, as in the notebooks.
    truth = truth.reshape(-1, truth.shape[-1])
    predicted = predicted.reshape(-1, predicted.shape[-1])
    rss = np.sum((truth - predicted) ** 2, axis=0)
    tss = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
    return np.where(tss > 0, 1 - rss / np.where(tss > 0, tss, 1), (rss == 0).astype(float))


runs = []
for seed in range(args.seed, args.seed + args.K):
    directory = root / "results" / args.dataset / f"{prefix}seed={seed},data-seed={args.data_seed}"
    with np.load(directory / "result.npz", allow_pickle=False) as saved:
        loss = np.asarray(saved["loss_tot"]).reshape(-1)
    evaluation = None
    if (directory / "evaluation.npz").is_file():
        with np.load(directory / "evaluation.npz", allow_pickle=False) as saved:
            evaluation = {key: saved[key] for key in saved.files}
    else:
        print(f"Seed {seed}: evaluation.npz missing; plotting training loss only.")
    runs.append((seed, loss, evaluation))

title = f"{args.kernel.upper()}  |  {args.dataset}  |  latent dimension {args.D}"
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for i, (seed, loss, _) in enumerate(runs):
    axes[0].plot(np.arange(1, len(loss) + 1), loss, lw=1.2,
                 color=COLORS[i % len(COLORS)], label=f"Seed {seed}")
axes[0].set(title="Training objective", xlabel="Iteration", ylabel="Loss")
axes[0].legend()
evaluated = [(i, seed, ev) for i, (seed, _, ev) in enumerate(runs) if ev is not None]
if evaluated:
    values = np.array([float(ev["val_r2"]) for _, _, ev in evaluated])
    bars = axes[1].bar(np.arange(len(values)), values, width=0.55,
                       color=[COLORS[i % len(COLORS)] for i, _, _ in evaluated])
    axes[1].bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    axes[1].set_xticks(np.arange(len(values)), [str(seed) for _, seed, _ in evaluated])
    axes[1].axhline(0, color="#9aa7b5", lw=0.8)
    axes[1].margins(y=0.22)
    axes[1].set(title=f"Validation-selected KRR: {values.mean():.3f} ± {values.std(ddof=0):.3f}",
                xlabel="Training seed", ylabel=r"Best validation $R^2$")
else:
    axes[1].set_axis_off()
    axes[1].text(0.5, 0.5, "Run evaluate.py to add validation results", ha="center", va="center")
fig.suptitle(title, fontsize=16)
save_figure(fig, "overview")

# Use the same heatmap scale across the seeds for this experiment.
if evaluated:
    finite_scores = np.concatenate([ev["scores"][np.isfinite(ev["scores"])] for _, _, ev in evaluated])
    norm = Normalize(vmin=finite_scores.min(), vmax=finite_scores.max())

for i, seed, ev in evaluated:
    truth, predictions = ev["truth"], ev["predictions"]
    scores, sigmas, lambdas = ev["scores"], ev["sigma_range"], ev["lambda_range"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    ax = axes[0]
    im = ax.imshow(np.ma.masked_invalid(scores), origin="lower", aspect="auto", cmap="viridis", norm=norm)
    rows = np.linspace(0, len(sigmas) - 1, min(6, len(sigmas)), dtype=int)
    cols = np.linspace(0, len(lambdas) - 1, min(5, len(lambdas)), dtype=int)
    ax.set_yticks(rows, [f"{sigmas[j]:.1f}" for j in rows])
    ax.set_xticks(cols, [f"{lambdas[j]:.4g}" for j in cols], rotation=35)
    row = np.argmin(np.abs(sigmas - ev["best_sigma"]))
    col = np.argmin(np.abs(lambdas - ev["best_lambda"]))
    ax.scatter(col, row, marker="*", s=150, c="white", edgecolors="#263a55", linewidths=0.8)
    ax.grid(False)
    ax.set(title="KRR validation search", xlabel=r"Regularisation $\lambda$", ylabel=r"Kernel width $\sigma$")
    fig.colorbar(im, ax=ax, label=r"Mean validation $R^2$", shrink=0.85)

    coordinate_scores = r2(truth, predictions)
    for d, ax in enumerate(axes[1:]):
        x, y = truth[..., d].ravel(), predictions[..., d].ravel()
        stride = max(1, int(np.ceil(len(x) / 15000)))
        ax.scatter(x[::stride], y[::stride], s=5, alpha=0.22, color=COLORS[i % len(COLORS)], rasterized=True)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        padding = 0.04 * (hi - lo) if hi > lo else 0.1
        ax.plot([lo, hi], [lo, hi], "--", color=TRUTH, lw=1, label="Ideal")
        ax.set(xlim=(lo - padding, hi + padding), ylim=(lo - padding, hi + padding),
               title=rf"Coordinate {d + 1}: $R^2 = {coordinate_scores[d]:.3f}$",
               xlabel="True position", ylabel="Predicted position")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper left")
    fig.suptitle(f"{title}  |  seed {seed}  |  window {int(ev['window'])}", fontsize=15)
    save_figure(fig, f"evaluation_seed_{seed}")

    count = min(args.examples, truth.shape[0])
    fig, axes = plt.subplots(1, count, figsize=(4 * count, 4), squeeze=False, layout="constrained")
    for b, ax in enumerate(axes.ravel()):
        ax.plot(truth[b, :, 0], truth[b, :, 1], color=TRUTH, lw=1.8, label="Truth")
        ax.plot(predictions[b, :, 0], predictions[b, :, 1], color=PREDICTED, lw=1.4, alpha=0.9, label="Predicted")
        ax.scatter(*truth[b, 0, :2], color=TRUTH, marker="o", s=25, zorder=3)
        ax.scatter(*predictions[b, 0, :2], color=PREDICTED, marker="o", s=25, zorder=3)
        ax.set(title=f"Validation sequence {b + 1}", xlabel="x", ylabel="y", aspect="equal")
        ax.legend()
    fig.suptitle(f"{title}  |  seed {seed}  |  trajectories (dots mark starts)", fontsize=14)
    save_figure(fig, f"trajectories_seed_{seed}")

print(f"Saved PNG and PDF figures to: {output}")

# A dataset-level overview in raw units, shared by all model configurations.
from src import datasets

dataset = datasets.load_dataset(args.dataset, args.data_seed)
observations = np.asarray(dataset.train_data[0])
states = np.asarray(dataset.train_states)
fig = plt.figure(figsize=(12, 6), layout="constrained")
grid = fig.add_gridspec(2, 3)
ax = fig.add_subplot(grid[:, 0])
for b in range(min(args.examples, len(states))):
    color = COLORS[b % len(COLORS)]
    ax.plot(states[b, :, 0], states[b, :, 1], color=color, lw=1.4, label=f"Sequence {b + 1}")
    ax.scatter(*states[b, 0, :2], color=color, s=25, zorder=3)
ax.set(title="True trajectories", xlabel="x", ylabel="y", aspect="equal")
ax.legend()

if observations.ndim >= 4:
    times = np.linspace(0, observations.shape[1] - 1, 4, dtype=int)
    vmin, vmax = observations.min(), observations.max()
    for panel, t in enumerate(times):
        ax = fig.add_subplot(grid[panel // 2, 1 + panel % 2])
        frame = observations[0, t]
        if frame.ndim == 3 and frame.shape[-1] == 1:
            frame = frame[..., 0]
        if frame.ndim == 2:
            ax.imshow(frame, cmap="gray", vmin=vmin, vmax=vmax)
        else:
            ax.imshow(frame)
        ax.set_title(f"Sequence 1, time {t}")
        ax.set_axis_off()
else:
    ax = fig.add_subplot(grid[0, 1:])
    for d in range(observations.shape[-1]):
        ax.plot(observations[0, :, d], lw=1, label=f"Channel {d + 1}")
    ax.set(title="Raw observations · sequence 1", xlabel="Time index", ylabel="Observation")
    ax.legend(ncol=min(5, observations.shape[-1]), fontsize=8)
    ax = fig.add_subplot(grid[1, 1:])
    for d, label in enumerate(("x", "y")):
        ax.plot(states[0, :, d], lw=1.5, color=COLORS[d], label=label)
    ax.set(title="True position · sequence 1", xlabel="Time index", ylabel="Position")
    ax.legend()
fig.suptitle(f"{args.dataset}  |  unstandardised training data  |  dataset seed {args.data_seed}", fontsize=16)
dataset_folder = root / "results" / args.dataset
save_figure(fig, f"dataset_data-seed_{args.data_seed}", folder=dataset_folder)
print(f"Saved unstandardised dataset overview to: {dataset_folder}")
