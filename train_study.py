import argparse

from src.dataset import ROOT
from train_unet import train

BUDGETS = (5000, 10000, 20000)
STUDY = ROOT / "results" / "study"


def fit(target, device):
    updates = 5000 if target == "epsilon" else 20000
    train(
        updates=updates,
        device=device,
        batch=8,
        dest=STUDY / target,
        target=target,
        checkpoints=BUDGETS,
        horizon=20000,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target", choices=["both", "epsilon", "velocity"], default="both"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for target in ["velocity", "epsilon"] if args.target == "both" else [args.target]:
        fit(target, args.device)
