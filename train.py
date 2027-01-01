import argparse
import copy

import numpy as np
import torch

from src.dataset import ROOT, load
from src.diffusion import Denoiser, T, forward_noise, schedule
from src.preprocessing import encode, fit_pca, logspec


def train(updates=5000, device="cpu", dest=ROOT / "results", seed=42, transform=None):
    if updates < 1:
        raise ValueError("Choose a positive update count")
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    x, y, tr, _source = load()
    print("Train and test:", np.bincount(y[tr]), np.bincount(y[~tr]), flush=True)
    logs = logspec(x[tr])
    p = fit_pca(logs) if transform is None else transform
    print("PCA variance", p["variance"], flush=True)
    if transform is None:
        np.savez_compressed(dest / "pca.npz", **p)
    X = torch.tensor(encode(logs, p), device=device)
    labels = torch.tensor(y[tr], dtype=torch.long, device=device)
    a = schedule(device)
    model = Denoiser().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=5e-5)
    history = []
    for step in range(1, updates + 1):
        ids = torch.randint(len(X), (128,), device=device)
        t = torch.randint(1, T + 1, (128,), device=device)
        eps = torch.randn_like(X[ids])
        xt = forward_noise(X[ids], t, a, eps)
        cond = labels[ids].masked_fill(torch.rand(128, device=device) < 0.15, 3)
        loss = (model(xt, t, cond) - eps).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 0.01)
        history.append(loss.item())
        if step % 500 == 0 or step == updates:
            print(step, round(float(np.mean(history[-500:])), 5), flush=True)
    torch.save(ema.cpu().state_dict(), dest / "ema.pt")
    np.save(dest / "loss.npy", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    train(args.updates, args.device)
