import base64
import json

import numpy as np
import torch

from src.dataset import ROOT, load
from src.diffusion import schedule
from src.evaluation import acoustic
from src.preprocessing import logspec
from src.probes import codes, load_pair


def controls(mu, features):
    correlations = np.corrcoef(mu.T, features.T)[:64, 64:]
    axes = []
    for feature in [0, 3, 1]:
        available = [i for i in range(64) if i not in [a["index"] for a in axes]]
        index = max(available, key=lambda i: abs(correlations[i, feature]))
        r = correlations[index, feature]
        axes.append(
            {
                "index": index,
                "scale": float(mu[:, index].std() * np.sign(r)),
                "r": round(float(r), 3),
            }
        )
    return axes


def build():
    torch.set_num_threads(2)
    vae, state, net = load_pair()
    x, _, tr, _ = load()
    mu, _ = codes(vae, torch.from_numpy(logspec(x[tr])))
    axes = controls(mu.numpy(), acoustic(x[tr]))
    tensors = {
        **net.state_dict(),
        **{"decoder." + k: v for k, v in vae.decoder.state_dict().items()},
        "center": vae.center,
        "mean": state["mean"],
        "scale": state["scale"],
        "alpha": schedule("cpu"),
    }
    weights = {
        name: base64.b64encode(value.numpy().astype("<f4").tobytes()).decode()
        for name, value in tensors.items()
    }
    src = ROOT / "synth"
    page = (src / "studio.html").read_text()
    for key, content in [
        ("STYLE", "studio.css"),
        ("ENGINE", "engine.js"),
        ("APP", "studio.js"),
    ]:
        page = page.replace("@@" + key + "@@", (src / content).read_text())
    page = page.replace(
        "@@MODEL@@",
        json.dumps({"weights": weights, "axes": axes}, separators=(",", ":")),
    )
    (ROOT / "Impact_Studio.html").write_text(page)
    print(axes)


if __name__ == "__main__":
    build()
