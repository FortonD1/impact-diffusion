import base64
import csv
import io
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io.wavfile import read, write

from src.dataset import RATE, ROOT, N
from src.evaluation import acoustic
from src.preprocessing import logspec
from train_repeats import OUT


def uri(data, kind):
    return "data:" + kind + ";base64," + base64.b64encode(data.getvalue()).decode()


def panel(name, title, labels):
    rate, audio = read(OUT / (name + ".wav"))
    if rate != RATE or len(audio) != len(labels) * (N + RATE // 4):
        raise ValueError("Unexpected preview length")
    parts = audio.reshape(len(labels), -1)[:, :N]
    frames = parts.astype(np.float32) / (32767 * 0.45)
    items = []
    for label, clip, features, spectrum in zip(
        labels, parts, acoustic(frames), logspec(frames)
    ):
        stream = io.BytesIO()
        write(stream, RATE, clip)
        png = io.BytesIO()
        plt.imsave(
            png, spectrum, format="png", origin="lower", cmap="magma", vmin=0, vmax=5
        )
        items.append(
            {
                "label": label,
                "audio": uri(stream, "audio/wav"),
                "image": uri(png, "image/png"),
                "hz": round(features[0]),
                "db": round(features[3], 1),
            }
        )
    return {"title": title, "items": items}


def build():
    torch.set_num_threads(2)
    with (OUT / "paths.csv").open() as f:
        coords = [
            f"{float(r['value']):+.2f}"
            for r in csv.DictReader(f)
            if r["path"] == "coordinate"
        ]
    with (OUT / "anchors.csv").open() as f:
        index = next(csv.DictReader(f))["coordinate"]
    with (OUT / "units.csv").open() as f:
        unit = next(csv.DictReader(f))["unit"]
    steps = [f"{i / 6:.0%}" for i in range(7)]
    groups = [
        panel("coordinate", f"Latent coordinate {index}", coords),
        panel("metal_wood", "Metal → wood", steps),
        panel("metal_cloth", "Metal → cloth", steps),
        panel("neurons", "Decoder neurons", ["Original", "1 off", "16 off", "128 off"]),
        panel(
            "layers",
            "Decoder layers",
            [
                "Original",
                f"Unit {unit} off",
                "Layer 0 × 0.5",
                "Layer 3 × 0.5",
                "Layer 5 × 0.5",
            ],
        ),
        panel("blocks", "Denoiser blocks", ["Original", "Skip 0", "Skip 1", "Skip 2"]),
    ]
    template = (ROOT / "src" / "listen.html").read_text()
    (ROOT / "Listen.html").write_text(
        template.replace("GROUP_DATA", json.dumps(groups, ensure_ascii=False))
    )


if __name__ == "__main__":
    build()
