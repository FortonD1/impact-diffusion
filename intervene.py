import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from explore import anchors, listen
from generate import save
from src.dataset import CLASSES, ROOT, load
from src.evaluation import acoustic
from src.preprocessing import logspec, render
from src.probes import codes, diffuse, edit_decoder, load_pair
from study import write_table
from train_repeats import OUT


def layer_edit(vae, z, layer, gain):
    size = vae.decoder[: layer + 1](z[:1]).numel()
    return edit_decoder(vae, z, range(size), gain, layer)


def compare_edit(vae, z, layer, units, gain, coordinate, value):
    before = vae.decode(z)
    if coordinate is not None:
        if value is None or not 0 <= coordinate < z.shape[1]:
            raise ValueError("Provide a valid coordinate and value")
        changed = z.clone()
        changed[:, coordinate] = value
        after = vae.decode(changed)
    elif units is None:
        after = layer_edit(vae, z, layer, gain)
    else:
        after = edit_decoder(vae, z, units, gain, layer)
    return before, after


def pair(before, after, seed=50):
    return [render(v.numpy(), seed=seed) for v in (before, after)]


@torch.no_grad()
def report():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    vae, _, _ = load_pair()
    x, y, tr, _ = load()
    mu, _ = codes(vae, torch.from_numpy(logspec(x)))
    corr = np.corrcoef(mu[tr].numpy().T, acoustic(x[tr])[:, 0])[:-1, -1]
    index = int(np.argmax(abs(corr)))
    low, high = torch.quantile(mu[tr, index], torch.tensor([0.05, 0.95]))
    changes = []
    for batch in mu[~tr].split(48):
        a, b = batch.clone(), batch.clone()
        a[:, index] = low
        b[:, index] = high
        first, second = pair(vae.decode(a), vae.decode(b), seed=50 + len(changes))
        changes.append(acoustic(second) - acoustic(first))
    d = np.concatenate(changes)
    write_table(
        OUT / "coordinate_changes.csv",
        [
            {
                "row": idx,
                "material": CLASSES[y[idx]],
                "centroid_hz": delta[0],
                "late_db": delta[3],
            }
            for idx, delta in zip(np.flatnonzero(~tr), d)
        ],
    )
    z = mu[anchors(mu, y, tr)]
    before = vae.decode(z)
    top = vae.decoder[0](mu[tr]).std(0).argmax().item()
    effects = [(f"Unit {top} off", edit_decoder(vae, z, [top]))]
    for layer in [0, 3, 5]:
        effects.append((f"Layer {layer} × 0.5", layer_edit(vae, z, layer, 0.5)))
    fig, axes = plt.subplots(
        2, 2, figsize=(9, 4.6), layout="constrained", sharex=True, sharey=True
    )
    original = render(before.numpy(), seed=50)
    baseline = acoustic(original)
    track = [original[0]]
    rows = []
    for ax, (name, after) in zip(axes.flat, effects):
        delta = (after - before)[0].numpy()
        limit = max(abs(delta).max(), 1e-6)
        image = ax.imshow(
            delta,
            extent=[0, 512, 0, 8],
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )
        fig.colorbar(image, ax=ax, shrink=0.8)
        ax.set_title(name)
        audio = render(after.numpy(), seed=50)
        track.append(audio[0])
        differences = acoustic(audio) - baseline
        for k, material in enumerate(CLASSES):
            change = differences[k]
            rows.append(
                {
                    "edit": name,
                    "material": material,
                    "rmse": (after[k] - before[k]).square().mean().sqrt().item(),
                    "centroid_hz": change[0],
                    "late_db": change[3],
                }
            )
    for ax in axes[1]:
        ax.set_xlabel("Time (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (kHz)")
    fig.savefig(OUT / "layers.png", dpi=150)
    plt.close(fig)
    listen("layers", track)
    write_table(OUT / "layers.csv", rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(
        description="Compare one original and one edited impact."
    )
    parser.add_argument("--material", choices=CLASSES, default="metal")
    parser.add_argument("--layer", choices=[0, 3, 5], type=int, default=0)
    parser.add_argument("--gain", type=float, default=0.0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--units", type=int, nargs="+")
    group.add_argument("--coordinate", type=int)
    group.add_argument("--skip", type=int, choices=[0, 1, 2])
    group.add_argument("--whole-layer", action="store_true")
    parser.add_argument("--value", type=float)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.report:
        report()
        return
    if args.coordinate is not None and args.value is None:
        parser.error("Use --value with --coordinate")
    vae, state, net = load_pair()
    k = CLASSES.index(args.material)
    if args.skip is not None:
        before, after = [
            vae.decode(diffuse(net, state, k, skip=j)[:1]) for j in (None, args.skip)
        ]
    else:
        x, y, tr, _ = load()
        mu, _ = codes(vae, torch.from_numpy(logspec(x)))
        z = mu[[anchors(mu, y, tr)[k]]]
        units = args.units
        if units is None and not args.whole_layer and args.coordinate is None:
            units = (
                [
                    vae.decoder[: args.layer + 1](mu[tr][:64])
                    .flatten(1)
                    .std(0)
                    .argmax()
                    .item()
                ]
                if args.layer
                else [vae.decoder[0](mu[tr]).std(0).argmax().item()]
            )
            print("Selected unit", units[0])
        before, after = compare_edit(
            vae, z, args.layer, units, args.gain, args.coordinate, args.value
        )
    first, second = pair(before, after)
    folder = ROOT / "new_audio"
    folder.mkdir(exist_ok=True)
    path = folder / "edit.wav"
    save(path, np.concatenate([first[0], np.zeros(4000), second[0]]) * 0.45)
    print(path)
    print("Centroid (Hz), bandwidth (Hz), peak (Hz), late/early (dB)")
    print(np.round(acoustic(np.concatenate([first, second])), 2))


if __name__ == "__main__":
    main()
