import matplotlib.pyplot as plt
import numpy as np
import torch

from generate import restore
from src.dataset import CLASSES, ROOT, load
from src.diffusion import Denoiser, sample
from src.evaluation import acoustic
from src.preprocessing import decode, logspec, render
from src.probes import codes
from src.vae import draw, restore_latent
from study import measures, reference, write_table
from train_repeats import OUT, SEEDS

DRAWS = (50, 51, 52)


def evaluate():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    real, scale, classifier = reference()
    _, transform = restore()
    rows = []
    summary = []
    identities = []
    x, _, tr, _ = load()
    logs = torch.from_numpy(logspec(x))
    centroid = acoustic(x)[:, 0]
    for seed in SEEDS:
        print(seed, flush=True)
        pca = ROOT / "results" if seed == 42 else OUT / str(seed) / "pca"
        latent = (
            ROOT / "results" / "latent" / "strong"
            if seed == 42
            else OUT / str(seed) / "strong"
        )
        model, _ = restore_latent(latent)
        mu, _ = codes(model, logs)
        correlations = np.corrcoef(mu[tr].numpy().T, centroid[tr])[:-1, -1]
        top = int(np.argmax(abs(correlations)))
        unit = int(model.decoder[0](mu[tr]).std(0).argmax())
        identities.append(
            {
                "seed": seed,
                "coordinate": top,
                "unit": unit,
                "train_r": correlations[top],
                "test_r": np.corrcoef(mu[~tr, top], centroid[~tr])[0, 1],
                "test_r_28": np.corrcoef(mu[~tr, 28], centroid[~tr])[0, 1],
            }
        )
        net = Denoiser()
        net.load_state_dict(
            torch.load(pca / "ema.pt", map_location="cpu", weights_only=True)
        )
        net.eval()
        for draw_seed in DRAWS:
            noise = torch.randn(
                48, 64, generator=torch.Generator().manual_seed(draw_seed)
            )
            for k, material in enumerate(CLASSES):
                z = sample(net, torch.full((48,), k), noise, 50, 1.0)
                a = render(decode(z.numpy(), transform), seed=draw_seed)
                b = draw(latent, k, 48, draw_seed)
                for name, wave in [("PCA", a), ("VAE", b)]:
                    result = measures(acoustic(wave), real[k], scale, classifier, k)
                    rows.append(
                        {
                            "training": seed,
                            "sampling": draw_seed,
                            "model": name,
                            "material": material,
                            **result,
                        }
                    )
        scores = {
            name: np.mean(
                [
                    r["distance"]
                    for r in rows
                    if r["training"] == seed and r["model"] == name
                ]
            )
            for name in ["PCA", "VAE"]
        }
        summary.append(
            {"seed": seed, **scores, "difference": scores["VAE"] - scores["PCA"]}
        )
        print(summary[-1], flush=True)
    write_table(OUT / "repeats.csv", rows)
    write_table(OUT / "paired.csv", summary)
    write_table(OUT / "identities.csv", identities)
    fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
    for key, color in [("PCA", "#ad4d2e"), ("VAE", "#146958")]:
        values = [r[key] for r in summary]
        print(key, np.mean(values), np.std(values, ddof=1))
        ax.scatter(SEEDS, values, color=color, label=key, s=55, zorder=3)
    for row in summary:
        ax.plot([row["seed"]] * 2, [row["PCA"], row["VAE"]], color="#8c9cab", lw=2)
    ax.set(
        xticks=SEEDS,
        xlabel="Training seed",
        ylabel="Feature distance",
        title="Matched training runs · lower is better",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=2, frameon=False, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "stability.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    evaluate()
