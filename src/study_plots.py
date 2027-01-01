import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io.wavfile import read

from generate import load_checkpoint, save

from .dataset import CLASSES, RATE
from .unet import SHAPE, sample_unet

TEAL = "#14786f"
RUST = "#b44925"
INK = "#273b56"


def read_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def plot_results(folder):
    rows = read_rows(folder / "summary.csv")
    velocity = [r for r in rows if r["target"] == "velocity"]
    checkpoints = [r for r in velocity if float(r["guidance"]) == 1]
    sweep = [r for r in velocity if int(r["updates"]) == 20000]
    real = np.mean([float(r["agreement"]) for r in read_rows(folder / "reference.csv")])
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    ax = axes[0, 0]
    for target, label, color in [
        ("velocity", "Velocity", TEAL),
        ("epsilon", "Noise", RUST),
    ]:
        subset = (
            checkpoints
            if target == "velocity"
            else [r for r in rows if r["target"] == target]
        )
        ax.plot(
            [int(r["updates"]) / 1000 for r in subset],
            [float(r["distance"]) for r in subset],
            "o-",
            label=label,
            color=color,
        )
    ax.set(
        title="Training budget at guidance 1",
        xlabel="Thousands of updates",
        ylabel="Feature distance",
        xticks=[5, 10, 20],
    )
    ax.legend(frameon=False)
    weights = [float(r["guidance"]) for r in sweep]
    for ax, key, title, ylabel in zip(
        axes.flat[1:],
        ["distance", "agreement", "spread_ratio"],
        ["Distribution match", "Material agreement", "Within-material spread"],
        ["Feature distance", "Fraction correct", "Ratio to held-out spread"],
    ):
        ax.plot(weights, [float(r[key]) for r in sweep], "o-", color=TEAL)
        ax.set(title=title, xlabel="Guidance weight", ylabel=ylabel, xticks=weights)
        if key == "agreement":
            ax.axhline(real, ls="--", color=INK, label="Held-out")
            ax.axhline(1 / 3, ls=":", color=RUST, label="Chance")
            ax.set_ylim(0, 1.02)
            ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center")
        if key == "spread_ratio":
            ax.axhline(1, ls="--", color=INK, label="Held-out")
            ax.legend(frameon=False)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "study.png", dpi=160)
    plt.close(fig)
    clips = []
    for label in CLASSES:
        for w in [0, 1, 3]:
            rate, audio = read(folder / "audio" / f"velocity_20000_w{w}_{label}.wav")
            if rate != RATE:
                raise ValueError("Unexpected sample rate")
            clips.extend([audio.astype(float) / 65536, np.zeros(4000)])
        clips.append(np.zeros(7500))
    save(folder / "guidance.wav", np.concatenate(clips))


def trajectory(folder):
    model, _, _, target = load_checkpoint(folder / "velocity" / "20000" / "ema.pt")
    noise = torch.randn(1, 1, *SHAPE, generator=torch.Generator().manual_seed(50))
    trace = {}
    sample_unet(model, torch.tensor([0]), noise, steps=100, target=target, trace=trace)
    fig, axes = plt.subplots(
        2, 3, figsize=(10, 4.7), sharex=True, sharey=True, layout="constrained"
    )
    for ax, t in zip(axes.flat, [200, 150, 100, 50, 10, 0]):
        field = trace[t][0, 0]
        image = ax.imshow(
            field.numpy(),
            origin="lower",
            extent=[0, 512, 0, 8],
            aspect="auto",
            cmap="RdBu_r",
            vmin=-3,
            vmax=3,
        )
        ax.set_title(f"t = {t}")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (kHz)")
    for ax in axes[1]:
        ax.set_xlabel("Time (ms)")
    fig.colorbar(image, ax=axes, label="Standardized state", shrink=0.8)
    fig.savefig(folder / "trajectory.png", dpi=160)
    plt.close(fig)
