from contextlib import contextmanager

import torch

from .diffusion import Denoiser, sample
from .vae import OUT, restore_latent


def load_pair(name="strong"):
    folder = OUT / name
    vae, state = restore_latent(folder)
    net = Denoiser(state["dim"])
    net.load_state_dict(
        torch.load(folder / "ema.pt", map_location="cpu", weights_only=True)
    )
    return vae, state, net.eval().requires_grad_(False)


@torch.no_grad()
def codes(vae, logs):
    return torch.cat([torch.stack(vae.encode(x)) for x in logs.split(64)], 1)


def interpolate(start, end, steps=7):
    if steps < 2:
        raise ValueError("Choose at least two endpoints")
    return torch.lerp(start, end, torch.linspace(0, 1, steps)[:, None])


def traverse(z, index, values):
    if not 0 <= index < z.shape[-1]:
        raise IndexError("Coordinate outside latent vector")
    result = z.expand(len(values), -1).clone()
    result[:, index] = torch.as_tensor(values, dtype=z.dtype)
    return result


@contextmanager
def temporary_hook(layer, operation):
    handle = layer.register_forward_hook(operation)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def edit_decoder(vae, z, units=(), gain=0.0, layer=0):
    if layer not in (0, 3, 5):
        raise ValueError("Choose decoder layer 0, 3 or 5")

    def modify(module, inputs, output):
        flat = output.flatten(1).clone()
        if any(i < 0 or i >= flat.shape[1] for i in units):
            raise IndexError("Unit outside activation map")
        flat[:, list(units)] *= gain
        return flat.reshape_as(output)

    with temporary_hook(vae.decoder[layer], modify):
        return vae.decode(z)


@torch.no_grad()
def diffuse(net, state, label, seed=50, count=48, skip=None):
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(count, state["dim"], generator=rng)
    y = torch.full((count,), label, dtype=torch.long)
    if skip is None:
        result = sample(net, y, noise, 50, 1.0)
    else:
        if not 0 <= skip < len(net.blocks):
            raise IndexError("Invalid residual block")
        with temporary_hook(net.blocks[skip], lambda module, inputs, output: inputs[0]):
            result = sample(net, y, noise, 50, 1.0)
    return result * state["scale"] + state["mean"]
