import json
import shutil
import subprocess
import unittest

import torch

from src.dataset import ROOT
from src.diffusion import schedule
from src.probes import load_pair


@unittest.skipUnless(shutil.which("node"), "Requires Node.js 18 or later")
class WalkthroughTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        _, _, cls.net = load_pair()
        script = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync("Impact_Studio.html", "utf8");
const scripts = Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/g), m => m[1]);
const engine = vm.runInNewContext(scripts[0]+scripts[1]+";engine", {atob});
const trace = [], other = [];
const z = engine.sample(781, 1, trace);
engine.sample(781, 0, other);
const same = (a,b) => a.length === b.length && a.every((v,i) => v === b[i]);
const result = {
    frame: trace[25],
    connected: trace.slice(0,-1).every((f,i) => same(f.next, trace[i+1].x)),
    final: same(engine.unscale(trace[50].x), z),
    projection: same(trace[0].projected, other[0].projected),
    conditioned: !same(trace[0].hidden[0], other[0].hidden[0])
};
process.stdout.write(JSON.stringify(result, (k,v) => ArrayBuffer.isView(v) ? Array.from(v) : v));
"""
        cls.data = json.loads(subprocess.check_output(["node", "-e", script], cwd=ROOT))

    def test_linked_steps(self):
        self.assertTrue(self.data["connected"])
        self.assertTrue(self.data["final"])

    def test_material_conditioning(self):
        self.assertTrue(self.data["projection"])
        self.assertTrue(self.data["conditioned"])

    @torch.no_grad()
    def test_layer_values(self):
        def check(values, key, expected):
            torch.testing.assert_close(
                torch.tensor([values[key]]),
                expected,
                atol=3e-5,
                rtol=3e-5,
                msg=lambda m: f"{key}: {m}",
            )

        f = self.data["frame"]
        net = self.net
        x = torch.tensor([f["x"]])
        angles = torch.tensor([[f["t"]]]) * net.freq
        time = net.time(torch.cat([angles.cos(), angles.sin()], 1))
        material = net.label(torch.tensor([1]))
        condition = time + material
        h = net.input(x)
        check(f, "projected", h)
        check(f, "time", time)
        check(f, "material", material)
        check(f, "condition", condition)
        self.assertEqual(len(f["blocks"]), len(net.blocks))
        for i, block in enumerate(net.blocks):
            b = f["blocks"][i]
            check(b, "input", h)
            gamma, beta = block.cond(condition).chunk(2, -1)
            check(b, "gamma", gamma)
            check(b, "beta", beta)
            u = block.norm(h)
            check(b, "norm", u)
            v = u * (1 + gamma) + beta
            check(b, "modulated", v)
            for name, layer in zip(
                ("first", "middle", "second", "residual"), block.net
            ):
                v = layer(v)
                check(b, name, v)
            h = h + v
            check(f["hidden"], i, h)
        eps = net.output(h)
        check(f, "eps", eps)
        a = schedule("cpu")
        now, after = a[f["t"]], a[f["t"] - 4]
        clean = ((x - (1 - now).sqrt() * eps) / now.sqrt()).clamp(-4, 4)
        check(f, "clean", clean)
        check(f, "next", after.sqrt() * clean + (1 - after).sqrt() * eps)
