import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from generate import load_checkpoint, synthesize
from src.diffusion import schedule
from src.unet import SHAPE, objective, recover, sample_unet
from study import measures, reference
from train_unet import train


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(12)
        torch.set_num_threads(2)

    def test_training_targets(self):
        clean = torch.randn(3, 1, 7, 9)
        noise = torch.randn_like(clean)
        times = torch.tensor([1, 100, 200])
        a = schedule("cpu")
        c = a[times, None, None, None].sqrt()
        s = (1 - a[times, None, None, None]).sqrt()
        noisy = c * clean + s * noise
        for target, truth in [("velocity", c * noise - s * clean), ("epsilon", noise)]:

            def oracle(x, t, y, expected=truth):
                torch.testing.assert_close(x, noisy)
                return expected

            loss = objective(oracle, clean, torch.arange(3), times, noise, a, target)
            self.assertEqual(loss.item(), 0)
            x, e = recover(noisy, truth, c.square(), target)
            torch.testing.assert_close(x, clean, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(e, noise)

    def test_guidance_and_trace(self):
        def constant(x, t, y):
            return torch.ones_like(x) * (y[:, None, None, None] != 3) * 0.1

        x = torch.zeros(1, 1, 4, 4)
        y = torch.tensor([1])
        for weight in (0, 0.5, 1, 1.5, 2, 3):
            result = sample_unet(constant, y, x, 1, weight)
            expected = -weight * 0.1 * (1 - schedule("cpu")[-1]).sqrt()
            torch.testing.assert_close(result, torch.full_like(x, expected))
        trace = {}
        last = sample_unet(constant, y, x, 100, trace=trace)
        self.assertTrue({200, 150, 100, 50, 10, 0} <= trace.keys())
        torch.testing.assert_close(trace[200], x)
        torch.testing.assert_close(trace[0], last)

    def test_metrics(self):
        real, scale, classifier = reference()
        for i, features in enumerate(real):
            result = measures(features, features, scale, classifier, i)
            self.assertEqual(result["distance"], 0)
            self.assertAlmostEqual(result["spread_ratio"], 1)
            collapsed = np.repeat(features[:1], 10, axis=0)
            self.assertAlmostEqual(
                measures(collapsed, features, scale, classifier, i)["spread_ratio"], 0
            )

    def test_checkpoint_roundtrip(self):
        with TemporaryDirectory() as d:
            for target in ["epsilon", "velocity"]:
                dest = Path(d) / target
                train(
                    updates=2,
                    batch=2,
                    dest=dest,
                    target=target,
                    checkpoints=(1, 2),
                    horizon=20000,
                )
                self.assertTrue((dest / "1" / "ema.pt").exists())
                state = load_checkpoint(dest / "2" / "ema.pt")
                self.assertEqual(state[-1], target)
                self.assertEqual(state[1].shape, SHAPE)
                a, b = [
                    synthesize(state, name, 1, 50, 4, 0) for name in ("metal", "wood")
                ]
                self.assertTrue(np.isfinite(a).all())
                np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
