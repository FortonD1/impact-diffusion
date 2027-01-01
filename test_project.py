import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.io.wavfile import read

from generate import generate, restore, restore_unet, save
from src.dataset import CLASSES, RATE, N, load
from src.diffusion import sample, schedule
from src.preprocessing import decode, encode, invert, logspec, stft
from src.unet import SHAPE, objective, sample_unet


class ImpactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cls.x, cls.y, cls.train, cls.source = load()
        cls.pca, cls.params = restore()
        cls.net, cls.mean, cls.std = restore_unet()

    def test_recording_split(self):
        self.assertEqual(self.x.shape, (2295, N))
        self.assertTrue(np.isfinite(self.x).all())
        self.assertEqual(self.train.sum(), 1786)
        a, b = set(self.source[self.train]), set(self.source[~self.train])
        self.assertEqual((len(a), len(b)), (75, 21))
        self.assertTrue(a.isdisjoint(b))

    def test_transforms(self):
        wave = torch.from_numpy(self.x[:4])
        torch.testing.assert_close(invert(stft(wave)), wave, atol=2e-6, rtol=1e-5)
        h = logspec(self.x[:4])
        self.assertEqual(decode(encode(h, self.params), self.params).shape, h.shape)
        self.assertEqual(h.shape[1:], SHAPE)
        self.assertEqual(tuple(self.mean.shape), SHAPE)
        self.assertTrue((self.std >= 0.2).all())

    def test_schedule(self):
        a = schedule("cpu")
        self.assertTrue(a[0] == 1 and torch.all(a[1:] < a[:-1]) and a[-1] > 0)

    def test_velocity_recovery(self):
        a = schedule("cpu")
        clean = torch.rand(2, 1, *SHAPE)
        noise = torch.randn_like(clean)
        c, s = a[-1].sqrt(), (1 - a[-1]).sqrt()

        def oracle(x, t, y):
            return c * noise - s * clean

        result = sample_unet(oracle, torch.arange(2), c * clean + s * noise, 1)
        torch.testing.assert_close(result, clean)

    def test_backward(self):
        x = torch.randn(2, 1, *SHAPE)
        loss = objective(
            self.net,
            x,
            torch.arange(2),
            torch.tensor([1, 200]),
            torch.randn_like(x),
            schedule("cpu"),
        )
        loss.backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in self.net.parameters()
            )
        )
        self.net.zero_grad()

    def test_material_conditioning(self):
        for model, fn, shape in [
            (self.net, sample_unet, (1, *SHAPE)),
            (self.pca, sample, (64,)),
        ]:
            noise = torch.randn(1, *shape).expand(3, *shape).contiguous()
            for weight in [0, 1]:
                z = fn(model, torch.arange(3), noise, 10, weight)
                for i in [1, 2]:
                    self.assertEqual(
                        torch.allclose(z[0], z[i], rtol=1e-4, atol=1e-4), weight == 0
                    )

    def test_audio(self):
        with TemporaryDirectory() as d:
            for model in ["pca", "unet"]:
                for material in CLASSES:
                    out = generate(material, count=2, steps=10, model_type=model)
                    self.assertEqual(out.shape, (2, N))
                    self.assertTrue(np.isfinite(out).all())
                    self.assertTrue(0.01 < abs(out).max() <= 0.901)
                    path = Path(d) / "sample.wav"
                    save(path, out[0])
                    rate, wave = read(path)
                    self.assertEqual((rate, len(wave)), (RATE, N))
                    np.testing.assert_allclose(wave / 32767, out[0], atol=2e-5)
                np.testing.assert_allclose(
                    out,
                    generate(material, count=2, steps=10, model_type=model),
                    atol=1e-5,
                )

    def test_invalid_steps(self):
        for model in ["pca", "unet"]:
            with self.assertRaises(ValueError):
                generate("metal", count=1, steps=0, model_type=model)


if __name__ == "__main__":
    unittest.main()
