import itertools
import math

import torch
from torch import nn

T = 200


def schedule(device):
    u = torch.linspace(0, 1, T + 1, device=device)
    a = torch.cos((u + 0.008) / 1.008 * math.pi / 2).square()
    return (a / a[0]).clamp_min(1e-5)


def forward_noise(x, t, a, noise):
    ab = a[t, None]
    return ab.sqrt() * x + (1 - ab).sqrt() * noise


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.cond = nn.Linear(width, 2 * width)
        self.net = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, x, h):
        scale, shift = self.cond(h).chunk(2, -1)
        return x + self.net(self.norm(x) * (1 + scale) + shift)


class Denoiser(nn.Module):
    def __init__(self, dim=64, width=128):
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0, -6, 32)))
        self.time = nn.Sequential(
            nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.label = nn.Embedding(4, width)
        self.input = nn.Linear(dim, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(3))
        self.output = nn.Linear(width, dim)

    def forward(self, x, t, y):
        angles = t[:, None] * self.freq
        h = self.time(torch.cat([angles.cos(), angles.sin()], 1)) + self.label(y)
        x = self.input(x)
        for block in self.blocks:
            x = block(x, h)
        return self.output(x)


@torch.no_grad()
def sample(model, y, x, steps=50, guidance=1.5):
    if not 1 <= steps <= T:
        raise ValueError("Steps must be between 1 and 200")
    a = schedule(x.device)
    times = torch.linspace(T, 0, steps + 1).round().int().tolist()
    for i, j in itertools.pairwise(times):
        both = torch.cat([y, torch.full_like(y, 3)])
        e, u = model(torch.cat([x, x]), torch.full_like(both, i), both).chunk(2)
        eps = u + guidance * (e - u)
        clean = ((x - (1 - a[i]).sqrt() * eps) / a[i].sqrt()).clamp(-4, 4)
        x = a[j].sqrt() * clean + (1 - a[j]).sqrt() * eps
    return x
