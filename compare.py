import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from generate import generate, save
from src.dataset import CLASSES, ROOT, load
from src.evaluation import acoustic, distance
from src.preprocessing import logspec

FEATURES = ["centroid_hz", "bandwidth_hz", "peak_hz", "late_db"]
MODELS = ["real", "pca", "unet"]
COLORS = ["#384359", "#2b7882", "#be592e"]


def plots(bank, scores, folder):
    fig, axes = plt.subplots(
        3, 3, figsize=(10, 5.8), layout="constrained", sharex=True, sharey=True
    )
    for i, material in enumerate(CLASSES):
        for j, key in enumerate(MODELS):
            ax = axes[i, j]
            v = bank[key, material]
            image = ax.imshow(
                logspec(v[:1])[0],
                origin="lower",
                aspect="auto",
                extent=[0, 512, 0, 8],
                cmap="magma",
                vmin=0,
                vmax=5,
            )
            if i == 0:
                ax.set_title(
                    ["Held-out recording", "PCA diffusion", "U-Net diffusion"][j]
                )
            if j == 0:
                ax.set_ylabel(material.title() + "\nFrequency (kHz)")
            if i == 2:
                ax.set_xlabel("Time (ms)")
    fig.colorbar(image, ax=axes, label="Log magnitude", shrink=0.75)
    fig.savefig(folder / "spectrograms.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    xs = np.arange(4)
    for idx, key in enumerate(MODELS[1:]):
        averages = np.mean([scores[key, m] for m in CLASSES], axis=0)
        axes[0].bar(
            xs + (idx - 0.5) * 0.35,
            averages,
            width=0.35,
            color=COLORS[idx + 1],
            label=key.upper() if key == "pca" else "U-Net",
        )
    axes[0].set_xticks(xs, ["Centroid", "Bandwidth", "Peak", "Decay"])
    axes[0].set(
        ylabel="Mean scaled Wasserstein distance",
        title="Feature mismatch · lower is better",
    )
    axes[0].legend(frameon=False)
    for idx, key in enumerate(MODELS):
        x = bank[key, "metal"]
        frames = x.reshape(len(x), 64, 128)
        power = np.mean(frames**2, axis=-1)
        db = 10 * np.log10(1e-10 + power / power.max(1, keepdims=True))
        axes[1].plot(
            4 + np.arange(64) * 8,
            np.median(db, 0),
            label=["Held-out", "PCA", "U-Net"][idx],
            color=COLORS[idx],
        )
    axes[1].set(
        xlabel="Time (ms)",
        ylabel="Median relative power (dB)",
        title="Metal · impact decay",
    )
    axes[1].legend(frameon=False)
    for a in axes:
        a.grid(axis="y", alpha=0.2)
        a.set_axisbelow(True)
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


def compare():
    torch.set_num_threads(2)
    folder = ROOT / "results" / "comparison"
    folder.mkdir(exist_ok=True, parents=True)
    x, y, tr, _ = load()
    scale = acoustic(x[tr]).std(0)
    bank = {}
    rows = []
    scores = {}
    track = []
    for i, material in enumerate(CLASSES):
        real = x[(~tr) & (y == i)]
        reference = acoustic(real)
        for key in MODELS:
            print(key, material, flush=True)
            data = (
                real
                if key == "real"
                else generate(
                    material, count=48, steps=50, seed=50, guidance=1.0, model_type=key
                )
            )
            if not np.isfinite(data).all() or np.any(abs(data).max(1) < 0.01):
                raise ValueError("Invalid audio")
            stats = acoustic(data)
            bank[key, material] = data
            mismatch = distance(reference, stats, scale)
            scores[key, material] = mismatch
            rows.append(
                [
                    key,
                    material,
                    len(data),
                    *np.median(stats, 0),
                    *mismatch,
                    mismatch.mean(),
                ]
            )
            if key != "real":
                for j, clip in enumerate(data[:4]):
                    save(folder / f"{key}_{material}_{j}.wav", clip)
        for j in range(2):
            for key in ["pca", "unet"]:
                track.extend([bank[key, material][j] * 0.45, np.zeros(4000)])
        track.append(np.zeros(7500))
    save(folder / "preview.wav", np.concatenate(track))
    plots(bank, scores, folder)
    with (folder / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "material",
                "n",
                *FEATURES,
                *["wd_" + k for k in FEATURES],
                "mean_wd",
            ]
        )
        writer.writerows(rows)
    for key in MODELS[1:]:
        print(key, np.mean([scores[key, m] for m in CLASSES]))


if __name__ == "__main__":
    compare()
