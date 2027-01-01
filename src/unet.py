import itertools

import torch
import torch.nn.functional as F
from torch import nn

from .diffusion import T, schedule

SHAPE = (257, 65)


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(4, channels)
        self.affine = nn.Linear(96, 2 * channels)
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x, h):
        scale, bias = self.affine(h)[:, :, None, None].chunk(2, dim=1)
        return x + self.net(self.norm(x) * (1 + scale) + bias)


class SpectralUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0, -6, 32)))
        self.register_buffer(
            "coords",
            torch.stack(
                torch.meshgrid(
                    torch.linspace(-1, 1, 65), torch.linspace(-1, 1, 17), indexing="ij"
                )
            )[None],
        )
        self.time = nn.Sequential(nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 96))
        self.material = nn.Embedding(4, 96)
        self.start = nn.Conv2d(18, 24, 3, padding=1)
        self.enc1 = Residual(24)
        self.down1 = nn.Conv2d(24, 40, 3, stride=2, padding=1)
        self.enc2 = Residual(40)
        self.down2 = nn.Conv2d(40, 64, 3, stride=2, padding=1)
        self.middle = nn.ModuleList([Residual(64), Residual(64)])
        self.merge2 = nn.Conv2d(104, 40, 1)
        self.dec2 = Residual(40)
        self.merge1 = nn.Conv2d(64, 24, 1)
        self.dec1 = Residual(24)
        self.end = nn.Conv2d(24, 16, 3, padding=1)

    def forward(self, x, t, y):
        angles = t[:, None] * self.freq
        h = self.time(torch.cat([angles.cos(), angles.sin()], 1)) + self.material(y)
        packed = F.pixel_unshuffle(F.pad(x, (0, 3, 0, 3)), 4)
        inputs = torch.cat([packed, self.coords.expand(len(x), -1, -1, -1)], 1)
        first = self.enc1(self.start(inputs), h)
        second = self.enc2(self.down1(first), h)
        z = self.down2(second)
        for block in self.middle:
            z = block(z, h)
        z = self.dec2(
            self.merge2(
                torch.cat([F.interpolate(z, size=second.shape[-2:]), second], 1)
            ),
            h,
        )
        z = self.dec1(
            self.merge1(torch.cat([F.interpolate(z, size=first.shape[-2:]), first], 1)),
            h,
        )
        return F.pixel_shuffle(self.end(z), 4)[:, :, :257, :65]


def objective(model, x, y, t, noise, a, target="velocity"):
    c = a[t].sqrt()[:, None, None, None]
    s = (1 - a[t]).sqrt()[:, None, None, None]
    if target not in ("velocity", "epsilon"):
        raise ValueError("Unknown prediction target")
    truth = c * noise - s * x if target == "velocity" else noise
    return F.mse_loss(model(c * x + s * noise, t, y), truth)


def recover(x, prediction, alpha, target):
    c, s = alpha.sqrt(), (1 - alpha).sqrt()
    if target == "velocity":
        return c * x - s * prediction, s * x + c * prediction
    if target == "epsilon":
        return (x - s * prediction) / c, prediction
    raise ValueError("Unknown prediction target")


@torch.no_grad()
def sample_unet(model, y, x, steps=50, guidance=1.0, target="velocity", trace=None):
    if not 1 <= steps <= T:
        raise ValueError("Steps must be between 1 and 200")
    a = schedule(x.device)
    times = torch.linspace(T, 0, steps + 1).round().int().tolist()
    if trace is not None:
        trace[T] = x.detach().cpu().clone()
    for i, j in itertools.pairwise(times):
        t = torch.full_like(y, i)
        if guidance == 1.0:
            prediction = model(x, t, y)
        else:
            uncond = model(x, t, torch.full_like(y, 3))
            prediction = (
                uncond
                if guidance == 0
                else uncond + guidance * (model(x, t, y) - uncond)
            )
        clean, eps = recover(x, prediction, a[i], target)
        x = a[j].sqrt() * clean.clamp(-5, 5) + (1 - a[j]).sqrt() * eps
        if trace is not None:
            trace[j] = x.detach().cpu().clone()
    return x
