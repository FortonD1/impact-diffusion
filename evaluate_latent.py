import numpy as np
import torch

from generate import generate, restore, save
from src.dataset import CLASSES, RATE, load
from src.evaluation import acoustic, distance
from src.preprocessing import decode, encode, fit_pca, logspec
from src.vae import CONFIGS, OUT, restore_latent, terms
from study import measures, reference, write_table

SEEDS = (50, 51, 52)


def reconstruction():
    x, _, tr, _ = load()
    logs = logspec(x)
    test = torch.from_numpy(logs[~tr])
    rows = []
    for dim in [32, 64, 128]:
        p = restore()[1] if dim == 64 else fit_pca(logs[tr], dim)
        estimate = decode(encode(logs[~tr], p), p)
        error = np.sqrt(np.mean((estimate - logs[~tr]) ** 2))
        rows.append(
            {"model": f"pca{dim}", "dim": dim, "beta": "", "rmse": error, "kl": ""}
        )
    for name, (dim, beta) in CONFIGS.items():
        model, _ = restore_latent(OUT / name)
        mu, lv = torch.cat(
            [torch.stack(model.encode(batch)) for batch in test.split(64)], 1
        )
        estimate = torch.cat([model.decode(z) for z in mu.split(64)])
        rec, kl = terms(test, estimate, mu, lv)
        error = (2 * rec / test[0].numel()).sqrt().item()
        rows.append(
            {"model": name, "dim": dim, "beta": beta, "rmse": error, "kl": kl.item()}
        )
    write_table(OUT / "reconstruction.csv", rows)
    return rows


def evaluate():
    torch.set_num_threads(2)
    real, scale, classifier = reference()
    pooled = np.concatenate(real)
    rec = reconstruction()
    examples = OUT / "audio"
    examples.mkdir(exist_ok=True)
    conditional = []
    marginal = []
    summary = []
    preview = {}
    for name in ["pca", *CONFIGS]:
        print(name, flush=True)
        scores = []
        for seed in SEEDS:
            for k, material in enumerate(CLASSES):
                kwargs = (
                    {"model_type": "pca"}
                    if name == "pca"
                    else {"model_type": "latent", "config": name}
                )
                audio = generate(material, count=48, seed=seed, **kwargs)
                stats = measures(acoustic(audio), real[k], scale, classifier, k)
                conditional.append(
                    {"model": name, "seed": seed, "material": material, **stats}
                )
                if seed == SEEDS[0]:
                    save(examples / f"{name}_{material}.wav", audio[0])
                    preview[name, material] = audio[0]
            row = {"conditional": np.mean([r["distance"] for r in conditional[-3:]])}
            if name != "pca":
                for mode in ["prior", "latent"]:
                    audio = generate(
                        "any", count=96, seed=seed, model_type=mode, config=name
                    )
                    value = distance(pooled, acoustic(audio), scale).mean()
                    row[mode] = value
                    marginal.append(
                        {
                            "model": name,
                            "seed": seed,
                            "sampler": mode,
                            "distance": value,
                        }
                    )
                    if seed == SEEDS[0]:
                        save(examples / f"{name}_{mode}.wav", audio[0])
            scores.append(row)
        values = [r["conditional"] for r in scores]
        result = {
            "model": name,
            "conditional": np.mean(values),
            "seed_sd": np.std(values, ddof=1),
            "prior": np.mean([r["prior"] for r in scores]) if name != "pca" else "",
            "unconditional": np.mean([r["latent"] for r in scores])
            if name != "pca"
            else "",
        }
        print(result, flush=True)
        summary.append(result)
    write_table(OUT / "by_material.csv", conditional)
    write_table(OUT / "marginal.csv", marginal)
    write_table(OUT / "summary.csv", summary)
    track = []
    for material in CLASSES:
        for name in ["pca", "d64"]:
            track.extend([preview[name, material] * 0.45, np.zeros(RATE // 4)])
        track.append(np.zeros(RATE // 2))
    save(OUT / "comparison.wav", np.concatenate(track))
    plot(rec, summary)


def plot(rec, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    errors = {r["model"]: r["rmse"] for r in rec}
    dims = [32, 64, 128]
    teal = "#16776e"
    rust = "#b34926"
    for key, label, color in [("pca", "PCA", rust), ("d", "VAE", teal)]:
        axes[0].plot(
            range(3),
            [errors[f"{key}{d}"] for d in dims],
            "o-",
            label=label,
            color=color,
        )
    axes[0].set(
        xticks=range(3),
        xticklabels=dims,
        title="Reconstruction",
        xlabel="Latent dimensions",
        ylabel="Log magnitude RMSE",
    )
    axes[0].legend(frameon=False)
    scores = {r["model"]: r for r in summary}
    names = ["weak", "d64", "strong"]
    for key, label, color in [
        ("prior", "Gaussian prior", rust),
        ("unconditional", "Diffusion", teal),
    ]:
        axes[1].plot(
            range(3), [scores[n][key] for n in names], "o-", color=color, label=label
        )
    axes[1].set(
        xticks=range(3),
        xticklabels=["0.1", "1", "5"],
        title="Unconditional generation",
        xlabel="KL weight at 64 dimensions",
        ylabel="Pooled feature distance",
    )
    axes[1].legend(frameon=False, fontsize=9)
    order = ["pca", "d32", "d64", "d128", "weak", "strong"]
    axes[2].barh(
        range(6),
        [scores[n]["conditional"] for n in order],
        xerr=[scores[n]["seed_sd"] for n in order],
        color=[rust] + [teal] * 5,
        capsize=3,
    )
    axes[2].set(
        yticks=range(6),
        yticklabels=["PCA 64", "VAE 32", "VAE 64", "VAE 128", "64, β=0.1", "64, β=5"],
        xlabel="Mean per-material distance",
        title="Conditional generation",
    )
    axes[2].invert_yaxis()
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax == axes[2] else "y", alpha=0.2)
    fig.savefig(OUT / "comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    evaluate()
