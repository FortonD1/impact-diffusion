import numpy as np
import torch
from sklearn.utils.extmath import randomized_svd

from .dataset import N

FFT, HOP = 512, 128


def stft(x):
    return torch.stft(
        x,
        FFT,
        HOP,
        window=torch.hann_window(FFT, device=x.device, dtype=x.dtype),
        center=True,
        pad_mode="constant",
        return_complex=True,
    )


def invert(z):
    return torch.istft(
        z,
        FFT,
        HOP,
        window=torch.hann_window(FFT, device=z.device, dtype=z.real.dtype),
        length=N,
    )


def logspec(x):
    return np.concatenate(
        [
            torch.log1p(stft(chunk).abs() * 10).numpy()
            for chunk in torch.as_tensor(x, dtype=torch.float32).split(64)
        ]
    )


def griffin(mag, iters=32, seed=5):
    rng = torch.Generator().manual_seed(seed)
    spec = torch.polar(mag, 2 * torch.pi * torch.rand(mag.shape, generator=rng))
    for _ in range(iters):
        z = stft(invert(spec))
        spec = mag * z / z.abs().clamp_min(1e-10)
    return invert(spec)


def normalize(x):
    return 0.9 * x / np.maximum(np.abs(x).max(axis=-1, keepdims=True), 1e-8)


def render(logs, iters=32, seed=5):
    mag = torch.expm1(torch.tensor(logs).clamp(0, 7.8)) / 10
    return normalize(griffin(mag, iters, seed).numpy())


def fit_pca(logs, dim=64):
    x = logs.reshape(len(logs), -1)
    center = x.mean(0)
    x = x - center
    _, s, V = randomized_svd(x, n_components=dim, n_iter=5, random_state=17)
    scale = np.maximum((x @ V.T).std(0), 1e-6)
    return {
        "center": center,
        "V": V,
        "scale": scale,
        "variance": float((s @ s) / np.sum(x * x)),
    }


def encode(logs, p):
    return ((logs.reshape(len(logs), -1) - p["center"]) @ p["V"].T) / p["scale"]


def decode(codes, p):
    return ((codes * p["scale"]) @ p["V"] + p["center"]).reshape(
        len(codes), FFT // 2 + 1, 1 + N // HOP
    )
