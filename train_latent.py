import argparse
import copy

import numpy as np
import torch

from src.dataset import load
from src.diffusion import Denoiser, T, forward_noise, schedule
from src.preprocessing import logspec
from src.vae import CONFIGS, OUT, AudioVAE, restore_latent, terms


def fit_vae(data, dim, beta, folder, updates, seed=42):
    torch.manual_seed(seed)
    model = AudioVAE(dim)
    model.center.copy_(data.mean(0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, updates, eta_min=0.0001
    )
    history = []
    for step in range(1, updates + 1):
        x = data[torch.randint(len(data), (32,))]
        rec, kl = terms(x, *model(x))
        loss = rec + beta * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 100.0, error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        history.append([rec.item(), kl.item()])
        if step % 250 == 0 or step == updates:
            print("VAE", step, np.mean(history[-100:], axis=0), flush=True)
    with torch.no_grad():
        mu, lv = torch.cat(
            [torch.stack(model.encode(batch)) for batch in data.split(64)], 1
        )
        mean = mu.mean(0)
        scale = (mu.var(0, unbiased=False) + lv.exp().mean(0)).sqrt().clamp_min(1e-5)
    torch.save(
        {
            "model": model.state_dict(),
            "dim": dim,
            "beta": beta,
            "mean": mean,
            "scale": scale,
            "updates": updates,
        },
        folder / "vae.pt",
    )
    np.save(folder / "vae_loss.npy", history)


def fit_diffusion(data, labels, folder, updates, seed=42):
    vae, state = restore_latent(folder)
    mu, lv = torch.cat([torch.stack(vae.encode(batch)) for batch in data.split(64)], 1)
    std = (lv * 0.5).exp()
    torch.manual_seed(seed)
    net = Denoiser(state["dim"])
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=5e-5)
    a = schedule("cpu")
    history = []
    generator = torch.Generator().manual_seed(seed + 31)
    for step in range(1, updates + 1):
        ids = torch.randint(len(data), (128,))
        t = torch.randint(1, T + 1, (128,))
        latent = mu[ids] + std[ids] * torch.randn(
            128, state["dim"], generator=generator
        )
        clean = (latent - state["mean"]) / state["scale"]
        noise = torch.randn_like(clean)
        cond = labels[ids].masked_fill(torch.rand(128) < 0.15, 3)
        loss = (net(forward_noise(clean, t, a, noise), t, cond) - noise).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        with torch.no_grad():
            for e, m in zip(ema.parameters(), net.parameters()):
                e.lerp_(m, 0.01)
        history.append(loss.item())
        if step % 1000 == 0 or step == updates:
            print("Diffusion", step, np.mean(history[-100:]), flush=True)
    torch.save(ema.state_dict(), folder / "ema.pt")
    np.save(folder / "diffusion_loss.npy", history)


def train(configs, vae_updates=2000, diffusion_updates=5000, root=OUT, seed=42):
    if min(vae_updates, diffusion_updates) < 1:
        raise ValueError("Updates must be positive")
    torch.set_num_threads(2)
    x, y, tr, _ = load()
    data = torch.from_numpy(logspec(x[tr]))
    labels = torch.tensor(y[tr], dtype=torch.long)
    for name in configs:
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        print(name, flush=True)
        fit_vae(data, *CONFIGS[name], folder, vae_updates, seed)
        fit_diffusion(data, labels, folder, diffusion_updates, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs", choices=list(CONFIGS), nargs="+", default=list(CONFIGS)
    )
    parser.add_argument("--vae-updates", type=int, default=2000)
    parser.add_argument("--diffusion-updates", type=int, default=5000)
    train(**vars(parser.parse_args()))
