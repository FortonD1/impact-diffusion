import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from generate import save
from src.dataset import CLASSES, RATE, load
from src.evaluation import acoustic
from src.preprocessing import logspec, render
from src.probes import codes, diffuse, edit_decoder, interpolate, load_pair, traverse
from study import measures, reference, write_table
from train_repeats import OUT

COLORS = ["#b34a27", "#126d62", "#7350a3"]


def listen(name, clips):
    save(
        OUT / f"{name}.wav",
        np.concatenate([np.r_[x * 0.45, np.zeros(RATE // 4)] for x in clips]),
    )


def sliced(a, b):
    directions = np.random.default_rng(42).standard_normal((a.shape[1], 128))
    directions /= np.linalg.norm(directions, axis=0)
    return np.mean(
        [
            wasserstein_distance(x, y)
            for x, y in zip((a @ directions).T, (b @ directions).T)
        ]
    )


def maps(logs, y, tr):
    fig, axes = plt.subplots(
        3, 3, figsize=(10, 8), layout="constrained", sharex="row", sharey="row"
    )
    rows = []
    for i, name in enumerate(["weak", "d64", "strong"]):
        vae, state, net = load_pair(name)
        mu, lv = codes(vae, logs)
        classifier = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)
        )
        classifier.fit(mu[tr].numpy(), y[tr])
        accuracy = balanced_accuracy_score(y[~tr], classifier.predict(mu[~tr].numpy()))
        projection = PCA(n_components=2, svd_solver="full").fit(mu[tr].numpy())
        rng = torch.Generator().manual_seed(7)
        posterior = mu[~tr] + (0.5 * lv[~tr]).exp() * torch.randn(
            mu[~tr].shape, generator=rng
        )
        generated = torch.cat(
            [diffuse(net, state, k, seed=70 + k, count=144) for k in range(3)]
        )
        gaussian = torch.randn(generated.shape, generator=rng)
        labels = np.repeat(np.arange(3), 144)

        def score(z, posterior=posterior, labels=labels):
            return np.mean(
                [
                    sliced(posterior[y[~tr] == k].numpy(), z[labels == k].numpy())
                    for k in range(3)
                ]
            )

        variance = projection.explained_variance_ratio_.sum()
        rows.append(
            {
                "beta": state["beta"],
                "variance": variance,
                "balanced_accuracy": accuracy,
                "gaussian": score(gaussian),
                "diffusion": score(generated),
            }
        )
        for j, (points, classes) in enumerate(
            [(mu[~tr], y[~tr]), (posterior, y[~tr]), (generated, labels)]
        ):
            ax = axes[i, j]
            xy = projection.transform(points.numpy())
            for k, material in enumerate(CLASSES):
                ax.scatter(
                    *xy[classes == k].T,
                    s=8,
                    c=COLORS[k],
                    alpha=0.55,
                    label=material,
                    edgecolors="none",
                )
            if i == 0:
                ax.set_title(
                    ["Held-out means", "Posterior draws", "Diffusion draws"][j]
                )
            if j == 0:
                ax.set_ylabel(f"β = {state['beta']:g} · PC2")
            if i == 2:
                ax.set_xlabel("PC1")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, markerscale=2)
    fig.savefig(OUT / "maps.png", dpi=150)
    plt.close(fig)
    write_table(OUT / "maps.csv", rows)
    return vae, state, net, mu


def anchors(mu, y, tr):
    ids = []
    for k in range(3):
        candidates = np.flatnonzero((~tr) & (y == k))
        center = mu[tr & (y == k)].mean(0)
        ids.append(candidates[(mu[candidates] - center).norm(dim=1).argmin().item()])
    return ids


def paths(vae, mu, x, y, tr):
    ids = anchors(mu, y, tr)
    corr = np.corrcoef(mu[tr].numpy().T, acoustic(x[tr])[:, 0])[:-1, -1]
    index = int(np.argmax(abs(corr)))
    values = torch.quantile(mu[tr, index], torch.linspace(0.05, 0.95, 7))
    series = {
        "metal_wood": interpolate(mu[ids[0]], mu[ids[1]]),
        "metal_cloth": interpolate(mu[ids[0]], mu[ids[2]]),
        "coordinate": traverse(mu[ids[0]], index, values),
    }
    rows = []
    fig, axes = plt.subplots(3, 2, figsize=(9, 6.6), layout="constrained")
    for i, (name, z) in enumerate(series.items()):
        decoded = vae.decode(z)
        audio = np.concatenate([render(h[None].numpy(), seed=50) for h in decoded])
        listen(name, audio)
        features = acoustic(audio)
        pos = values.numpy() if i == 2 else np.linspace(0, 1, len(z))
        for t, f in zip(pos, features):
            rows.append(
                {
                    "path": name,
                    "value": t,
                    "centroid_hz": f[0],
                    "bandwidth_hz": f[1],
                    "peak_hz": f[2],
                    "late_db": f[3],
                }
            )
        for j, col in enumerate([0, 3]):
            ax = axes[i, j]
            ax.plot(pos, features[:, col], "o-", color=COLORS[i])
            ax.set_xlabel(
                ["Metal → wood", "Metal → cloth", f"Coordinate {index} · metal anchor"][
                    i
                ]
            )
            ax.set_ylabel(["Centroid (Hz)", "Late / early (dB)"][j])
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "paths.png", dpi=150)
    plt.close(fig)
    write_table(OUT / "paths.csv", rows)
    write_table(
        OUT / "anchors.csv",
        [
            {
                "material": m,
                "row": idx,
                "coordinate": index,
                "train_correlation": corr[index],
            }
            for m, idx in zip(CLASSES, ids)
        ],
    )


def neurons(vae, mu, y, tr):
    rng = np.random.default_rng(17)
    chosen = np.concatenate(
        [
            rng.choice(np.flatnonzero((~tr) & (y == k)), 12, replace=False)
            for k in range(3)
        ]
    )
    z = mu[chosen]
    activation = vae.decoder[0](mu[tr])
    rank = activation.std(0).argsort(descending=True)
    base = vae.decode(z)
    original = render(base.numpy(), seed=50)
    clips = [original[0]]
    rows = []
    for n in [1, 16, 128]:
        units = rank[:n].tolist()
        edited = edit_decoder(vae, z, units)
        audio = render(edited.numpy(), seed=50)
        clips.append(audio[0])
        delta = np.abs(acoustic(audio) - acoustic(original))
        controls = []
        for _ in range(20):
            random = rng.choice(len(rank), n, replace=False).tolist()
            controls.append(
                (edit_decoder(vae, z, random) - base).square().mean().sqrt().item()
            )
        rows.append(
            {
                "units": n,
                "rmse": (edited - base).square().mean().sqrt().item(),
                "random_rmse": np.mean(controls),
                "centroid_change_hz": np.median(delta[:, 0]),
                "decay_change_db": np.median(delta[:, 3]),
            }
        )
    write_table(OUT / "neurons.csv", rows)
    write_table(
        OUT / "units.csv",
        [{"unit": j, "sd": activation[:, j].std().item()} for j in rank.tolist()],
    )
    listen("neurons", clips)
    return rows


def blocks(vae, state, net):
    real, scale, classifier = reference()
    rows = []
    clips = []
    for skip in [None, 0, 1, 2]:
        for k, material in enumerate(CLASSES):
            z = diffuse(net, state, k, skip=skip)
            audio = render(vae.decode(z).numpy(), seed=50)
            if k == 0:
                clips.append(audio[0])
            rows.append(
                {
                    "skip": "none" if skip is None else skip,
                    "material": material,
                    **measures(acoustic(audio), real[k], scale, classifier, k),
                }
            )
    listen("blocks", clips)
    write_table(OUT / "blocks.csv", rows)
    return rows


def plot(a, b):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for j, key in enumerate(["rmse", "random_rmse"]):
        axes[0].bar(
            np.arange(3) + (j - 0.5) * 0.36,
            [row[key] for row in a],
            0.36,
            color=COLORS[j],
            label=["Highest variability", "Random"][j],
        )
    axes[0].set(
        xticks=range(3),
        xticklabels=[1, 16, 128],
        xlabel="Decoder units silenced",
        ylabel="Change in log magnitude (RMSE)",
        title="Decoder activations",
    )
    axes[0].legend(frameon=False)
    axes[1].bar(
        range(4),
        [np.mean([v["distance"] for v in b[i : i + 3]]) for i in range(0, 12, 3)],
        color=[COLORS[1]] + [COLORS[0]] * 3,
    )
    axes[1].set(
        xticks=range(4),
        xticklabels=["None", "0", "1", "2"],
        xlabel="Residual block bypassed",
        ylabel="Feature distance",
        title="Denoiser at sampling time",
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "interventions.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def explore():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    x, y, tr, _ = load()
    vae, state, net, mu = maps(torch.from_numpy(logspec(x)), y, tr)
    paths(vae, mu, x, y, tr)
    plot(neurons(vae, mu, y, tr), blocks(vae, state, net))


if __name__ == "__main__":
    explore()
