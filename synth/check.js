const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync("Impact_Studio.html", "utf8");
const scripts = Array.from(
  html.matchAll(/<script>([\s\S]*?)<\/script>/g),
  (m) => m[1],
);
const engine = vm.runInNewContext(scripts[0] + scripts[1] + ";engine", {
  atob,
});
const array = (a) => Array.from(a);
const seed = 781;
const noise = engine.noise(seed);
const codes = [0, 1, 2].map((k) => engine.sample(seed, k));
const logs = engine.decode(codes[0]);
const rng = engine.random(seed ^ 0x5da72011);
const phase = logs.map(() => 2 * Math.PI * rng());
const result = {
  noise: array(noise),
  codes: codes.map(array),
  logs: array(logs),
  phase: array(phase),
  one: array(engine.render(logs, seed, 1)),
  audio: array(engine.render(logs, seed)),
};
if (process.argv.includes("--sweep")) {
  const folder = process.argv[3];
  for (let n = 0; n < 12; n++) {
    const seed = 100 + n;
    const label = n % 3;
    const code = engine.sample(seed, label);
    for (let i = 0; i < 3; i++)
      for (const gain of [-1, 1]) {
        const edits = [0, 0, 0];
        edits[i] = gain;
        const z = engine.mix([code], [1], edits);
        const audio = engine.render(engine.decode(z), seed);
        fs.writeFileSync(
          folder + "/" + n + "_" + i + "_" + gain + ".wav",
          Buffer.from(engine.wav(audio)),
        );
      }
  }
} else process.stdout.write(JSON.stringify(result));
