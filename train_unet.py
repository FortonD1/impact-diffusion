import argparse
import copy
import time

import numpy as np
import torch

from src.dataset import ROOT, load
from src.diffusion import T, schedule
from src.preprocessing import logspec
from src.unet import SpectralUNet, objective


def train(
    updates=3000,
    device="cpu",
    batch=8,
    dest=ROOT / "results" / "unet",
    target="velocity",
    checkpoints=(),
    horizon=None,
):
    if updates < 1 or batch < 1:
        raise ValueError("Choose a positive batch size and update count")
    horizon = horizon or updates
    if updates > horizon:
        raise ValueError("Schedule ends before training")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    dest.mkdir(parents=True, exist_ok=True)
    x, y, tr, _ = load()
    logs = logspec(x[tr])
    mean = logs.mean(0)
    std = logs.std(0).clip(min=0.2)
    X = torch.from_numpy((logs - mean) / std).unsqueeze(1).to(device)
    labels = torch.tensor(y[tr], dtype=torch.long, device=device)
    a = schedule(device)
    model = SpectralUNet().to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, horizon, eta_min=5e-5)
    history = []
    start = time.monotonic()
    print("Parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    for step in range(1, updates + 1):
        ids = torch.randint(len(X), (batch,), device=device)
        t = torch.randint(1, T + 1, (batch,), device=device)
        clean = X[ids]
        cond = labels[ids].masked_fill(torch.rand(batch, device=device) < 0.15, 3)
        loss = objective(model, clean, cond, t, torch.randn_like(clean), a, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 0.01)
        history.append(loss.item())
        if step in [10, 100] or step % 250 == 0 or step == updates:
            print(
                step,
                np.mean(history[-100:]),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if step in checkpoints or step == updates:
            out = dest / str(step) if checkpoints else dest
            out.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": ema.state_dict(),
                    "mean": torch.from_numpy(mean),
                    "std": torch.from_numpy(std),
                    "updates": step,
                    "batch": batch,
                    "target": target,
                    "horizon": horizon,
                },
                out / "ema.pt",
            )
            np.save(dest / "loss.npy", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    train(**vars(parser.parse_args()))
