import argparse
import csv

import numpy as np
import torch
from scipy.spatial.distance import pdist
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from generate import load_checkpoint, save, synthesize
from src.dataset import CLASSES, load
from src.evaluation import acoustic, distance
from train_study import BUDGETS, STUDY

WEIGHTS = (0, 0.5, 1, 1.5, 2, 3)
SETTINGS = [
    ("epsilon", 5000, 1),
    *(("velocity", n, 1) for n in BUDGETS[:-1]),
    *(("velocity", 20000, w) for w in WEIGHTS),
]
FEATURES = ["centroid", "bandwidth", "peak", "decay"]


def reference():
    x, y, tr, _ = load()
    features = acoustic(x)
    classifier = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    classifier.fit(features[tr], y[tr])
    real = [features[(~tr) & (y == k)] for k in range(len(CLASSES))]
    return real, features[tr].std(0), classifier


def measures(features, reference, scale, classifier, k):
    differences = distance(reference, features, scale)
    return {
        "distance": differences.mean(),
        "agreement": np.mean(classifier.predict(features) == k),
        "spread_ratio": pdist(features / scale).mean()
        / pdist(reference / scale).mean(),
        **dict(zip(FEATURES, differences)),
    }


def write_table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(settings=SETTINGS, folder=STUDY, count=48, steps=50, seed=50):
    torch.set_num_threads(2)
    real, scale, classifier = reference()
    folder.mkdir(exist_ok=True, parents=True)
    examples = folder / "audio"
    examples.mkdir(exist_ok=True)
    rows = []
    for target, updates, weight in settings:
        print(target, updates, weight, flush=True)
        model = load_checkpoint(folder / target / str(updates) / "ema.pt")
        if model[-1] != target:
            raise ValueError("Checkpoint does not match the requested target")
        shared = None
        for k, material in enumerate(CLASSES):
            if shared is None:
                audio = synthesize(model, material, count, seed, steps, weight)
                if weight == 0:
                    shared = audio
            else:
                audio = shared
            if not np.isfinite(audio).all() or np.any(abs(audio).max(1) < 0.01):
                raise ValueError("Invalid generated signal")
            save(examples / f"{target}_{updates}_w{weight:g}_{material}.wav", audio[0])
            rows.append(
                dict(
                    target=target,
                    updates=updates,
                    guidance=weight,
                    material=material,
                    **measures(acoustic(audio), real[k], scale, classifier, k),
                )
            )
    write_table(folder / "metrics.csv", rows)
    summary = []
    for group in range(0, len(rows), len(CLASSES)):
        chunk = rows[group : group + len(CLASSES)]
        summary.append(
            {
                **{key: chunk[0][key] for key in ["target", "updates", "guidance"]},
                **{
                    key: np.mean([r[key] for r in chunk])
                    for key in ["distance", "agreement", "spread_ratio", *FEATURES]
                },
            }
        )
    write_table(folder / "summary.csv", summary)
    write_table(
        folder / "reference.csv",
        [
            dict(material=name, **measures(real[k], real[k], scale, classifier, k))
            for k, name in enumerate(CLASSES)
        ],
    )
    return summary


if __name__ == "__main__":
    from src.study_plots import plot_results, trajectory

    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not args.plots_only:
        evaluate()
    plot_results(STUDY)
    trajectory(STUDY)
