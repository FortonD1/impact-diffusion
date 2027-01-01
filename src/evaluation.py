import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from .dataset import RATE


def acoustic(x):
    power = np.abs(np.fft.rfft(x, axis=1)) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1 / RATE)
    p = power / (power.sum(1, keepdims=True) + 1e-12)
    centroid = p @ f
    width = np.sqrt(np.maximum(0, p @ (f * f) - centroid**2))
    peak = f[power.argmax(1)]
    energy = x.astype(float) ** 2
    late = 10 * np.log10(
        (energy[:, 1600:].sum(1) + 1e-10) / (energy[:, :1600].sum(1) + 1e-10)
    )
    return np.stack([centroid, width, peak, late], axis=1)


def distance(ref, syn, std):
    return np.array([wasserstein_distance(a, b) for a, b in zip(ref.T, syn.T)]) / std


def neighbors(train, queries):
    return cdist(queries, train).min(1)
