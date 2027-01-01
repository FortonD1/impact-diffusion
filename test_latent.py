import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from generate import generate
from src.vae import CONFIGS, OUT, AudioVAE, draw, restore_latent, terms
from train_latent import fit_diffusion, fit_vae


class LatentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_loss(self):
        zeros = torch.zeros(2, 257, 65)
        mu = torch.zeros(2, 32)
        rec, kl = terms(zeros, zeros, mu, mu)
        self.assertEqual((rec.item(), kl.item()), (0, 0))
        rec, kl = terms(zeros, zeros + 1, mu + 1, mu)
        self.assertEqual((rec.item(), kl.item()), (257 * 65 / 2, 16))

    def test_shapes_and_gradients(self):
        for d in (32, 64, 128):
            net = AudioVAE(d)
            x = torch.rand(3, 257, 65)
            y, mu, lv = net(x)
            self.assertEqual(x.shape, y.shape)
            self.assertEqual(mu.shape, (3, d))
            self.assertEqual(lv.shape, mu.shape)
            sum(terms(x, y, mu, lv)).backward()
            self.assertTrue(
                all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in net.parameters()
                )
            )

    def test_frozen_encoder_and_sampling(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            x = torch.rand(9, 257, 65)
            fit_vae(x, 32, 1, folder, 2)
            model, state = restore_latent(folder)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            mu, lv = model.encode(x)
            torch.testing.assert_close(mu.mean(0), state["mean"])
            torch.testing.assert_close(
                mu.var(0, unbiased=False) + lv.exp().mean(0), state["scale"].square()
            )
            before = (folder / "vae.pt").read_bytes()
            fit_diffusion(x, torch.arange(9) % 3, folder, 2)
            self.assertEqual(before, (folder / "vae.pt").read_bytes())
            with self.assertRaises(ValueError):
                draw(folder, 0, prior=True)
            a = draw(folder, None, count=2, steps=5)
            b = draw(folder, 1, count=2, steps=5, guidance=0)
            np.testing.assert_allclose(a, b, atol=1e-5)
            self.assertTrue(np.isfinite(a).all())

    def test_saved_models(self):
        for name, (dim, beta) in CONFIGS.items():
            _, state = restore_latent(OUT / name)
            self.assertEqual((dim, beta), (state["dim"], state["beta"]))
            for mode, label in [("prior", "any"), ("latent", "metal")]:
                x = generate(label, count=2, steps=10, model_type=mode, config=name)
                self.assertEqual(x.shape, (2, 8192))
                self.assertTrue(np.isfinite(x).all())
                self.assertTrue(np.all(np.max(abs(x), axis=1) > 0.1))


if __name__ == "__main__":
    unittest.main()
