const el = (s) => document.querySelector(s),
  canvas = el("canvas"),
  ctx = canvas.getContext("2d");
const labels = Array.from(document.querySelectorAll("[data-k]"));
const sliders = ["Brightness", "Tail energy", "Bandwidth"].map((name, i) => {
  const label = document.createElement("label");
  label.innerHTML =
    '<span class="line"><span>' +
    name +
    " <small>z" +
    engine.axes[i].index +
    '</small></span><output>0.00</output></span><input type="range" min="-2" max="2" step="0.05" value="0">';
  el("#knobs").append(label);
  const input = label.querySelector("input");
  input.oninput = change;
  return input;
});
let seed = 781,
  weights = [1, 0, 0],
  codes,
  audio,
  logs,
  timer,
  context,
  player,
  animation,
  spectrum = false;

function draw() {
  if (!audio) return;
  const { width: W, height: H } = canvas;
  ctx.clearRect(0, 0, W, H);
  if (spectrum) {
    const raster = document.createElement("canvas");
    raster.width = 65;
    raster.height = 257;
    const c = raster.getContext("2d"),
      pixels = c.createImageData(65, 257);
    for (let i = 0; i < logs.length; i++) {
      const n = Math.max(0, Math.min(1, logs[i] / 5));
      const j = ((256 - Math.floor(i / 65)) * 65 + (i % 65)) * 4;
      pixels.data.set(
        [22 + 232 * n, 35 + 195 * n * n, 42 + 75 * Math.sin(n * Math.PI), 255],
        j,
      );
    }
    c.putImageData(pixels, 0, 0);
    ctx.drawImage(raster, 0, 0, W, H);
  } else {
    ctx.strokeStyle = "#81e0c8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let x = 0; x < W; x++) {
      const part = audio.subarray(
        Math.floor((x * 8192) / W),
        Math.floor(((x + 1) * 8192) / W),
      );
      ctx.moveTo(x, H / 2 - (Math.max(...part) * H) / 2 - 1);
      ctx.lineTo(x, H / 2 - (Math.min(...part) * H) / 2 + 1);
    }
    ctx.stroke();
  }
  ctx.fillStyle = "#bad6dd33";
  for (let i = 0; i <= 4; i++) ctx.fillRect((i * W) / 4, 0, 1.5, H);
}

function stop() {
  if (player) {
    player.stop();
    player = null;
  }
  if (animation) animation.cancel();
}

function update() {
  const x = 170 * weights[0] + 18 * weights[1] + 322 * weights[2],
    y = 176 - 161 * weights[0];
  el("#point").setAttribute("cx", x);
  el("#point").setAttribute("cy", y);
  const pct = weights.map((v) => Math.round(v * 100));
  pct[weights.indexOf(Math.max(...weights))] +=
    100 - pct.reduce((a, b) => a + b, 0);
  labels.forEach((b, k) => {
    b.querySelector("b").textContent = pct[k] + "%";
    b.classList.toggle("active", pct[k] === 100);
  });
  sliders.forEach(
    (s) =>
      (s.parentElement.querySelector("output").textContent = (+s.value).toFixed(
        2,
      )),
  );
  el("#seed").value = seed;
}

function synthesize() {
  clearTimeout(timer);
  timer = null;
  try {
    if (!codes) codes = [0, 1, 2].map((label) => engine.sample(seed, label));
    const z = engine.mix(
      codes,
      weights,
      sliders.map((s) => +s.value),
    );
    logs = engine.decode(z);
    audio = engine.render(logs, seed);
    if (!audio.every(Number.isFinite)) throw Error("Invalid audio");
    draw();
    el("#status").textContent = "Ready";
    el("#play").disabled = el("#save").disabled = false;
  } catch (error) {
    el("#status").textContent = "Generation failed";
    el("#play").disabled = el("#save").disabled = true;
    throw error;
  }
}

function change() {
  stop();
  clearTimeout(timer);
  update();
  el("#status").textContent = "Rendering…";
  timer = setTimeout(synthesize, 80);
}

function setSeed(value) {
  seed = value;
  codes = null;
  change();
}

function applySeed() {
  const field = el("#seed");
  if (!field.reportValidity() || field.value === "") {
    field.value = seed;
    return;
  }
  setSeed(+field.value);
}

function play() {
  if (timer) synthesize();
  if (!audio) return;
  stop();
  context ??= new AudioContext();
  context.resume();
  const buffer = context.createBuffer(1, 8192, 16000);
  buffer.getChannelData(0).set(audio);
  player = context.createBufferSource();
  player.buffer = buffer;
  const volume = context.createGain();
  volume.gain.value = 0.45;
  player.connect(volume).connect(context.destination);
  player.start();
  animation = el("#head").animate(
    [
      { left: "0%", opacity: 1 },
      { left: "100%", opacity: 1 },
    ],
    512,
  );
}

function move(e) {
  const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(
    el("#pad").getScreenCTM().inverse(),
  );
  const metal = Math.min(1, Math.max(0, (176 - pt.y) / 161));
  const cloth = Math.min(
    1 - metal,
    Math.max(0, (pt.x - 18 - metal * 152) / 304),
  );
  weights = [metal, 1 - metal - cloth, cloth];
  change();
}

el("#pad").onpointerdown = (e) => {
  el("#pad").setPointerCapture(e.pointerId);
  move(e);
};
el("#pad").onpointermove = (e) => {
  if (el("#pad").hasPointerCapture(e.pointerId)) move(e);
};
labels.forEach((b, k) => {
  b.onclick = () => {
    weights = weights.map((_, i) => Number(i === k));
    change();
  };
  b.onkeydown = (e) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key))
      return;
    e.preventDefault();
    const next = Math.max(
      0,
      Math.min(
        1,
        weights[k] + (["ArrowUp", "ArrowRight"].includes(e.key) ? 0.05 : -0.05),
      ),
    );
    weights = weights.map((v, i) =>
      i === k
        ? next
        : (1 - next) * (weights[k] === 1 ? 0.5 : v / (1 - weights[k])),
    );
    change();
  };
});
el("#center").onclick = () => {
  weights = [1 / 3, 1 / 3, 1 / 3];
  change();
};
el("#view").onclick = () => {
  spectrum = !spectrum;
  el("#view").textContent = spectrum ? "Waveform" : "Spectrum";
  draw();
};
el("#fresh").onclick = () =>
  setSeed(crypto.getRandomValues(new Uint32Array(1))[0]);
el("#apply").onclick = applySeed;
el("#seed").onkeydown = (e) => {
  if (e.key === "Enter") applySeed();
};
el("#reset").onclick = () => {
  sliders.forEach((s) => (s.value = 0));
  change();
};
el("#original").onclick = () => {
  sliders.forEach((s) => (s.value = 0));
  weights = [1, 0, 0];
  setSeed(781);
};
el("#play").onclick = play;
document.onkeydown = (e) => {
  if (
    e.code === "Space" &&
    !e.repeat &&
    !e.target.matches("button,input[type=number]")
  ) {
    e.preventDefault();
    play();
  }
};
el("#save").onclick = () => {
  if (timer) synthesize();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([engine.wav(audio)], { type: "audio/wav" }),
  );
  link.download =
    "impact-" +
    seed +
    "-" +
    weights.map((v) => Math.round(v * 100)).join("-") +
    "-" +
    sliders.map((s) => s.value).join("_") +
    ".wav";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
};
update();
setTimeout(synthesize, 10);
