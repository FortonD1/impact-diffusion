import torch
from torch import nn
from torch.nn import functional as F

from .dataset import ROOT
from .diffusion import Denoiser, sample
from .preprocessing import render

OUT = ROOT / "results" / "latent"
CONFIGS = {
    "d64": (64, 1.0),
    "d32": (32, 1.0),
    "d128": (128, 1.0),
    "weak": (64, 0.1),
    "strong": (64, 5.0),
}


class AudioVAE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("center", torch.zeros(257, 65))
        self.encoder = nn.Sequential(
            nn.Conv2d(16, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(32 * 9 * 3, dim * 2),
        )
        self.decoder = nn.Sequential(
            nn.Linear(dim, 32 * 9 * 3),
            nn.Unflatten(1, (32, 9, 3)),
            nn.ConvTranspose2d(32, 32, 3, 2, 1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 24, 3, 2, 1),
            nn.SiLU(),
            nn.ConvTranspose2d(24, 16, 3, 2, 1),
            nn.PixelShuffle(4),
        )

    def encode(self, x):
        packed = F.pixel_unshuffle(
            F.pad((x - self.center).unsqueeze(1), (0, 3, 0, 3)), 4
        )
        mu, logvar = self.encoder(packed).chunk(2, dim=1)
        return mu, logvar.clamp(-12, 6)

    def decode(self, z):
        return self.decoder(z)[:, 0, :257, :65] + self.center

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z), mu, logvar


def terms(x, reconstruction, mu, logvar):
    rec = 0.5 * (x - reconstruction).square().flatten(1).sum(1).mean()
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1).mean()
    return rec, kl


def restore_latent(folder):
    state = torch.load(folder / "vae.pt", map_location="cpu", weights_only=True)
    vae = AudioVAE(state["dim"])
    vae.load_state_dict(state["model"])
    return vae.eval().requires_grad_(False), state


@torch.no_grad()
def draw(folder, label, count=48, seed=50, steps=50, guidance=1.0, prior=False):
    if count < 1 or count > 256:
        raise ValueError("Choose 1 to 256 samples")
    vae, state = restore_latent(folder)
    dim = state["dim"]
    z = torch.randn(count, dim, generator=torch.Generator().manual_seed(seed))
    if prior and label is not None:
        raise ValueError("The Gaussian prior has no material label")
    if not prior:
        model = Denoiser(dim)
        model.load_state_dict(
            torch.load(folder / "ema.pt", map_location="cpu", weights_only=True)
        )
        labels = torch.full((count,), 3 if label is None else label, dtype=torch.long)
        z = (
            sample(model.eval(), labels, z, steps, guidance) * state["scale"]
            + state["mean"]
        )
    return render(vae.decode(z).numpy(), seed=seed)
