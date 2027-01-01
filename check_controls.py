import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io.wavfile import read

from src.dataset import CLASSES, ROOT
from src.evaluation import acoustic
from study import write_table


def check():
    rows = []
    with TemporaryDirectory() as folder:
        subprocess.run(
            ["node", "synth/check.js", "--sweep", folder], cwd=ROOT, check=True
        )
        for n in range(12):
            for i, name in enumerate(["brightness", "tail", "bandwidth"]):
                clips = [
                    read(Path(folder) / f"{n}_{i}_{gain}.wav")[1].astype(float) / 32767
                    for gain in [-1, 1]
                ]
                low, high = acoustic(np.stack(clips))
                delta = high - low
                rows.append(
                    {
                        "seed": 100 + n,
                        "material": CLASSES[n % 3],
                        "control": name,
                        "centroid_hz": delta[0],
                        "late_db": delta[3],
                        "width_hz": delta[1],
                    }
                )
    for control, key in zip(
        ["brightness", "tail", "bandwidth"], ["centroid_hz", "late_db", "width_hz"]
    ):
        d = [r[key] for r in rows if r["control"] == control]
        print(control, sum(v > 0 for v in d), np.median(d))
    write_table(ROOT / "results" / "controls.csv", rows)


if __name__ == "__main__":
    check()
