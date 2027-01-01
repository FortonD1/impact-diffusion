import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.io.wavfile import write

from src.dataset import CLASSES, RATE, ROOT
from src.diffusion import Denoiser, sample
from src.preprocessing import decode, render
from src.unet import SHAPE, SpectralUNet, sample_unet
from src.vae import CONFIGS, draw


def restore(folder=ROOT / "results"):
    m = Denoiser()
    m.load_state_dict(
        torch.load(folder / "ema.pt", map_location="cpu", weights_only=True)
    )
    return m.eval(), dict(np.load(folder / "pca.npz"))


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = SpectralUNet()
    net.load_state_dict(state["model"])
    return (
        net.to(memory_format=torch.channels_last).eval(),
        state["mean"],
        state["std"],
        state.get("target", "velocity"),
    )


def restore_unet(folder=ROOT / "results"):
    return load_checkpoint(folder / "unet" / "ema.pt")[:3]


def synthesize(checkpoint, material, count, seed, steps, guidance):
    net, mean, std, target = checkpoint
    noise = torch.randn(
        max(48, count), 1, *SHAPE, generator=torch.Generator().manual_seed(seed)
    )[:count]
    y = torch.full((count,), CLASSES.index(material))
    batch = torch.cat(
        [
            sample_unet(net, y[i : i + 8], noise[i : i + 8], steps, guidance, target)
            for i in range(0, count, 8)
        ]
    )
    logs = (batch[:, 0] * std + mean).numpy()
    return render(logs, seed=seed)


def generate(
    material,
    count=4,
    seed=50,
    steps=50,
    guidance=1.0,
    folder=ROOT / "results",
    model_type="pca",
    checkpoint=None,
    config="d64",
):
    if count < 1 or count > 128:
        raise ValueError("Choose 1 to 128 samples per call")
    if model_type == "unet":
        state = load_checkpoint(checkpoint or folder / "unet" / "ema.pt")
        return synthesize(state, material, count, seed, steps, guidance)
    if checkpoint is not None:
        raise ValueError("Custom checkpoints require --model unet")
    if model_type in ("latent", "prior"):
        if config not in CONFIGS:
            raise ValueError("Unknown VAE configuration")
        label = None if material == "any" else CLASSES.index(material)
        return draw(
            folder / "latent" / config,
            label,
            count,
            seed,
            steps,
            guidance,
            prior=model_type == "prior",
        )
    if model_type != "pca":
        raise ValueError("Unknown model")
    model, p = restore(folder)
    noise = torch.randn(
        max(48, count), 64, generator=torch.Generator().manual_seed(seed)
    )[:count]
    y = torch.full((count,), CLASSES.index(material))
    code = sample(model, y, noise, steps, guidance).numpy()
    return render(decode(code, p), seed=seed)


def save(path, x):
    write(path, RATE, np.round(np.clip(x, -1, 1) * 32767).astype("int16"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("material", choices=[*CLASSES, "any"])
    parser.add_argument(
        "--model", choices=["pca", "unet", "latent", "prior"], default="pca"
    )
    parser.add_argument("--config", choices=list(CONFIGS), default="d64")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=ROOT / "new_audio")
    args = parser.parse_args()
    if args.model == "prior" and args.material != "any":
        parser.error("Use any for unconditional VAE sampling")
    if args.material == "any" and args.model not in ("prior", "latent"):
        parser.error("Choose metal, wood or cloth")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    tag = (
        f"{args.model}_{args.config}"
        if args.model in ("latent", "prior")
        else args.model
    )
    if args.checkpoint:
        tag = f"{tag}_{args.checkpoint.parent.parent.name}_{args.checkpoint.parent.name}_w{args.guidance:g}"
    for i, x in enumerate(
        generate(
            args.material,
            args.count,
            args.seed,
            args.steps,
            args.guidance,
            model_type=args.model,
            checkpoint=args.checkpoint,
            config=args.config,
        )
    ):
        save(args.out / f"{tag}_{args.material}_{args.seed}_{i}.wav", x)
