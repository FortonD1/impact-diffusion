import json
import shutil
import subprocess
import unittest

import numpy as np
import torch

from src.dataset import ROOT
from src.diffusion import sample
from src.preprocessing import invert, stft
from src.probes import load_pair


class StudioTests(unittest.TestCase):
    def test_self_contained(self):
        html = (ROOT / "Impact_Studio.html").read_text()
        self.assertNotIn("@@", html)
        self.assertNotIn("<script src=", html)
        for file in ("studio.js", "engine.js", "studio.css"):
            self.assertIn((ROOT / "synth" / file).read_text(), html)

    @unittest.skipUnless(shutil.which("node"), "Requires Node.js 18 or later")
    def test_engine(self):
        torch.set_num_threads(2)
        data = json.loads(subprocess.check_output(["node", "synth/check.js"], cwd=ROOT))
        vae, state, net = load_pair()
        x = torch.tensor([data["noise"]])
        for i in range(3):
            latent = (
                sample(net, torch.tensor([i]), x, 50, 1.0) * state["scale"]
                + state["mean"]
            )
            torch.testing.assert_close(
                latent[0], torch.tensor(data["codes"][i]), atol=2e-4, rtol=2e-4
            )
        logs = vae.decode(torch.tensor(data["codes"][:1]))
        torch.testing.assert_close(
            logs.flatten(), torch.tensor(data["logs"]), atol=2e-5, rtol=1e-5
        )
        mag = (
            torch.tensor(data["logs"], dtype=torch.double)
            .reshape(1, 257, 65)
            .clamp(0, 7.8)
            .expm1()
            / 10
        )
        phase = torch.tensor(data["phase"], dtype=torch.double).reshape_as(mag)
        spec = torch.polar(mag, phase)
        for step in range(1, 33):
            projected = stft(invert(spec))
            spec = mag * projected / projected.abs().clamp_min(1e-10)
            if step in (1, 32):
                audio = invert(spec).flatten().numpy()
                audio *= 0.9 / np.max(abs(audio))
                np.testing.assert_allclose(
                    audio, data["one" if step == 1 else "audio"], atol=1e-5
                )


if __name__ == "__main__":
    unittest.main()
