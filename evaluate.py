import csv

import numpy as np
import torch

from generate import restore, save
from src.dataset import CLASSES, ROOT, load
from src.diffusion import sample
from src.evaluation import acoustic, distance, neighbors
from src.preprocessing import decode, encode, griffin, invert, logspec, render, stft


def evaluate():
    torch.set_num_threads(2)
    out = ROOT / "results"
    audio = out / "audio"
    audio.mkdir(exist_ok=True)
    x, y, tr, _source = load()
    model, p = restore()
    logs = logspec(x)
    z = encode(logs, p)
    assert np.isfinite(z).all()

    rng = np.random.default_rng(16)
    ids = np.concatenate(
        [rng.choice(np.where((~tr) & (y == k))[0], 20, replace=False) for k in range(3)]
    )
    originals = torch.tensor(x[ids])
    Z = stft(originals)
    recs = {"waveform": originals, "complex": invert(Z)}
    for n in [1, 8, 32]:
        recs["GL" + str(n)] = griffin(Z.abs(), n)
    recs["PCA_GL32"] = griffin(
        torch.tensor(np.expm1(decode(z[ids], p).clip(0, 7.8)) / 10), 32
    )
    with (out / "representation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["method", "median_relative_wave_error", "median_relative_magnitude_error"]
        )
        for name, r in recs.items():

            def error(a, b):
                return np.median(
                    ((a - b).flatten(1).norm(dim=1) / a.flatten(1).norm(dim=1)).numpy()
                )

            writer.writerow([name, error(originals, r), error(Z.abs(), stft(r).abs())])
            for j, label in enumerate(CLASSES):
                q = r[20 * j].numpy()
                save(audio / f"{label}_{name}.wav", 0.9 * q / max(abs(q).max(), 1e-8))
    train_stats = acoustic(x[tr])
    std = train_stats.std(0)
    heldout = x[~tr]
    refs = [acoustic(heldout[y[~tr] == k]) for k in range(3)]
    noise = torch.randn(48, 64, generator=torch.Generator().manual_seed(50))
    classes = torch.arange(3).repeat_interleave(len(noise))
    rows = []
    for steps, w in [(50, 0.0), (50, 1.0), (50, 1.5), (50, 3.0), (10, 1.0), (100, 1.0)]:
        latent = (
            sample(model, classes, noise.repeat(3, 1), steps, w)
            .numpy()
            .reshape(3, len(noise), -1)
        )
        if w == 0:
            assert np.allclose(latent[0], latent[1], atol=1e-5)
        for k, name in enumerate(CLASSES):
            wav = render(decode(latent[k], p), seed=50)
            assert np.isfinite(wav).all() and (abs(wav).max(1) > 0.1).all()
            stats = acoustic(wav)
            dist = distance(refs[k], stats, std)
            rows.append(
                [
                    steps,
                    w,
                    name,
                    *np.median(stats, 0),
                    *dist,
                    dist.mean(),
                    np.median(neighbors(z[tr], latent[k])),
                ]
            )
            if (steps, w) == (50, 1.0):
                for i in range(4):
                    save(audio / f"{name}_generated_{i}.wav", wav[i])
                np.save(out / f"{name}_generated.npy", wav)
    with (out / "generation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "steps",
                "guidance",
                "material",
                "centroid",
                "bandwidth",
                "peak",
                "late_db",
                "wd_centroid",
                "wd_bandwidth",
                "wd_peak",
                "wd_late",
                "mean_wd",
                "median_nn",
            ]
        )
        writer.writerows(rows)
    with (out / "heldout.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["material", "centroid", "bandwidth", "peak", "late_db", "median_nn"]
        )
        for k, name in enumerate(CLASSES):
            writer.writerow(
                [
                    name,
                    *np.median(refs[k], 0),
                    np.median(neighbors(z[tr], z[(~tr) & (y == k)])),
                ]
            )
    print("Evaluation complete.")


if __name__ == "__main__":
    evaluate()
