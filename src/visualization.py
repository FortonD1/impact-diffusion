import numpy as np
from matplotlib import pyplot as plt
from scipy.io.wavfile import read

from .dataset import CLASSES, RATE, ROOT, N
from .preprocessing import logspec


def audio(name):
    sr, x = read(ROOT / "results" / "audio" / (name + ".wav"))
    assert sr == RATE
    return x.astype("float32") / 32768


def compare():
    fig, axes = plt.subplots(
        3, 3, figsize=(10, 5.7), sharex=True, sharey=True, layout="constrained"
    )
    for i, mat in enumerate(CLASSES):
        for j, tag in enumerate(["waveform", "PCA_GL32", "generated_0"]):
            x = audio(mat + "_" + tag)
            z = logspec(x[None])[0]
            im = axes[i, j].imshow(
                z,
                aspect="auto",
                origin="lower",
                extent=(0, N / RATE, 0, RATE / 2000),
                cmap="magma",
                vmin=0,
                vmax=5,
            )
            if j == 0:
                axes[i, j].set_ylabel(mat.title() + "\nFrequency (kHz)")
            if i == 0:
                axes[i, j].set_title(
                    [
                        "Held-out recording",
                        "64 PCs + Griffin–Lim",
                        "Generated from noise",
                    ][j]
                )
            if i == 2:
                axes[i, j].set_xlabel("Seconds")
    fig.colorbar(im, ax=axes, label="log(1 + 10 |STFT|)", shrink=0.75)
    plt.show()


def training_curve():
    loss = np.load(ROOT / "results" / "loss.npy")
    _fig, ax = plt.subplots(figsize=(7, 2.7))
    n = min(len(loss), 100)
    ax.plot(
        np.arange(n, len(loss) + 1),
        np.convolve(loss, np.ones(n) / n, "valid"),
        color="#086f73",
    )
    ax.set(
        xlabel="Parameter update",
        ylabel="Noise MSE",
        title=f"Denoising objective · {n}-update moving average",
    )
    plt.tight_layout()
    plt.show()
