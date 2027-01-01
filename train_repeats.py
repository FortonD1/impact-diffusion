import argparse

from generate import restore
from src.dataset import ROOT
from train import train as train_pca
from train_latent import train as train_vae

SEEDS = (42, 43, 44, 45, 46)
OUT = ROOT / "results" / "analysis"


def repeat(seeds):
    transform = restore()[1]
    for seed in seeds:
        folder = OUT / str(seed)
        print("Training seed", seed, flush=True)
        train_vae(["strong"], root=folder, seed=seed)
        train_pca(dest=folder / "pca", seed=seed, transform=transform)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=SEEDS[1:], default=SEEDS[1:]
    )
    repeat(parser.parse_args().seeds)
