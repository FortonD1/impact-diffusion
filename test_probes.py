import unittest

import numpy as np
import torch

from explore import sliced
from src.probes import diffuse, edit_decoder, interpolate, load_pair, traverse


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.vae, cls.state, cls.net = load_pair()
        cls.z = torch.randn(2, 64, generator=torch.Generator().manual_seed(7))

    def test_interpolation(self):
        path = interpolate(*self.z)
        torch.testing.assert_close(path[0], self.z[0])
        torch.testing.assert_close(path[-1], self.z[1])
        torch.testing.assert_close(path[3], self.z.mean(0))

    def test_single_coordinate(self):
        path = traverse(self.z[0], 0, [-1.0, 0.0, 1.0])
        torch.testing.assert_close(path[:, 1:], self.z[0, 1:].expand(3, -1))
        torch.testing.assert_close(path[:, 0], torch.tensor([-1.0, 0.0, 1.0]))

    def test_decoder_hook(self):
        base = self.vae.decode(self.z)
        for layer in [0, 3, 5]:
            torch.testing.assert_close(
                edit_decoder(self.vae, self.z, [0], 1, layer), base
            )
            changed = edit_decoder(self.vae, self.z, [0, 1, 2], 0, layer)
            self.assertGreater((changed - base).abs().max().item(), 0)
            torch.testing.assert_close(self.vae.decode(self.z), base)
        with self.assertRaises(IndexError):
            edit_decoder(self.vae, self.z, [864])
        self.assertEqual(len(self.vae.decoder[0]._forward_hooks), 0)
        torch.testing.assert_close(self.vae.decode(self.z), base)

    def test_residual_bypass(self):
        base = diffuse(self.net, self.state, 0, count=2)
        for j in range(3):
            skipped = diffuse(self.net, self.state, 0, count=2, skip=j)
            self.assertFalse(torch.allclose(skipped, base))
            torch.testing.assert_close(diffuse(self.net, self.state, 0, count=2), base)

    def test_projection_distance(self):
        x = np.random.default_rng(42).normal(size=(80, 64))
        self.assertAlmostEqual(sliced(x, x[::-1]), 0)
        self.assertGreater(sliced(x, x + 1), 0)


if __name__ == "__main__":
    unittest.main()
