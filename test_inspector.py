import json
import shutil
import subprocess
import unittest

import torch

from src.dataset import ROOT
from src.probes import load_pair


@unittest.skipUnless(shutil.which("node"), "Requires Node.js 18 or later")
class InspectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.vae, cls.state, cls.net = load_pair()
        script = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync("Impact_Studio.html", "utf8");
const scripts = Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/g), m => m[1]);
const engine = vm.runInNewContext(scripts[0]+scripts[1]+";engine", {atob});
const trace=[], layers=[];
const z=engine.sample(781,0,trace);
const edited=engine.decode(z,layers,[[1],[3],[5]]);
const plain=engine.decode(z);
const restored=engine.decode(z,[],[[],[],[]]);
const result={
  times:trace.map(f=>f.t),
  frames:[0,25,49,50].map(i=>({x:Array.from(trace[i].x),hidden:trace[i].hidden.map(h=>Array.from(h))})),
  z:Array.from(z),
  layers:layers.map(l=>Array.from(l)),
  edited:Array.from(edited),
  reset:plain.every((v,i)=>v===restored[i]),
  changed:plain.some((v,i)=>v!==edited[i])
};
process.stdout.write(JSON.stringify(result));
"""
        cls.data = json.loads(subprocess.check_output(["node", "-e", script], cwd=ROOT))

    def test_trace(self):
        self.assertEqual(self.data["times"], list(range(200, -1, -4)))
        end = self.data["frames"][-1]
        self.assertEqual(end["hidden"], [])
        z = torch.tensor(end["x"]) * self.state["scale"] + self.state["mean"]
        torch.testing.assert_close(z, torch.tensor(self.data["z"]))

    def test_residual_activations(self):
        for t, frame in zip([200, 100, 4], self.data["frames"]):
            observed = []
            handles = [
                block.register_forward_hook(
                    lambda m, x, y, observed=observed: observed.append(y.flatten())
                )
                for block in self.net.blocks
            ]
            try:
                self.net(
                    torch.tensor([frame["x"]]), torch.tensor([t]), torch.tensor([0])
                )
            finally:
                for handle in handles:
                    handle.remove()
            self.assertEqual(len(frame["hidden"]), 3)
            for a, b in zip(observed, frame["hidden"]):
                torch.testing.assert_close(a, torch.tensor(b), atol=2e-5, rtol=2e-5)

    def test_decoder_maps_and_ablation(self):
        x = torch.tensor([self.data["z"]])
        for i, layer in enumerate(self.vae.decoder):
            x = layer(x)
            if i in (1, 3, 5):
                x[:, i] = 0
                torch.testing.assert_close(
                    x.flatten(),
                    torch.tensor(self.data["layers"][i // 2]),
                    atol=2e-5,
                    rtol=2e-5,
                )
        logs = x[:, 0, :257, :65] + self.vae.center
        torch.testing.assert_close(
            logs.flatten(), torch.tensor(self.data["edited"]), atol=2e-5, rtol=2e-5
        )
        self.assertTrue(self.data["changed"] and self.data["reset"])
