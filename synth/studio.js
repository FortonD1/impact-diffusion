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
    if (!codes) {
      inspector.trace = [[], [], []];
      codes = [0, 1, 2].map((label) =>
        engine.sample(seed, label, inspector.trace[label]),
      );
    }
    const z = engine.mix(
      codes,
      weights,
      sliders.map((s) => +s.value),
    );
    inspector.base = engine.mix(codes, weights, [0, 0, 0]);
    inspector.input = z;
    inspector.edited = z.map((v, i) =>
      inspector.zero.has(i) ? 0 : v + inspector.offset[i],
    );
    inspector.layers = [];
    logs = engine.decode(inspector.edited, inspector.layers, inspector.muted);
    audio = engine.render(logs, seed);
    if (!audio.every(Number.isFinite)) throw Error("Invalid audio");
    refreshPanel();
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
  el("#step").value = 0;
  stage = 0;
  pauseTrace();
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

function play(original = false, preview = null) {
  if (timer) synthesize();
  if (!audio) return;
  stop();
  context ??= new AudioContext();
  context.resume();
  const buffer = context.createBuffer(1, 8192, 16000);
  buffer
    .getChannelData(0)
    .set(
      preview ??
        (original === true
          ? engine.render(engine.decode(inspector.base), seed)
          : audio),
    );
  player = context.createBufferSource();
  player.buffer = buffer;
  const volume = context.createGain();
  volume.gain.value = 0.45;
  player.connect(volume).connect(context.destination);
  player.start();
  if (original === true || preview) return;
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
  clearPanel();
  setSeed(781);
};
el("#play").onclick = play;
document.onkeydown = (e) => {
  if (
    e.code === "Space" &&
    !e.repeat &&
    !e.target.matches("button,input,select,summary")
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

const inspector = {
  trace: [],
  offset: new Float64Array(64),
  zero: new Set(),
  muted: [new Set(), new Set(), new Set()],
  selected: 28,
  interval: null,
};
const panel = el("#network");
const signed = (v) => (v > 0 ? "+" : "") + v.toFixed(3);
const dimensions = [
  [32, 9, 3],
  [32, 17, 5],
  [24, 33, 9],
];

function colour(v, limit = 3) {
  const n = Math.min(1, Math.abs(v) / limit);
  const target = v < 0 ? [42, 93, 176] : [189, 62, 18];
  return target.map((c, i) => Math.round([243, 243, 239][i] * (1 - n) + c * n));
}

function paint(c, values, limit = 3, mode = "activation") {
  const g = c.getContext("2d"),
    image = g.createImageData(c.width, c.height);
  values.forEach((v, i) => {
    const row = Math.floor(i / c.width),
      col = i % c.width;
    const dest = ((c.height - 1 - row) * c.width + col) * 4;
    const n = Math.max(0, Math.min(1, v / 5));
    const rgb =
      mode === "log"
        ? [22 + 232 * n, 35 + 195 * n * n, 42 + 75 * Math.sin(n * Math.PI)]
        : colour(v, limit);
    image.data.set([...rgb, 255], dest);
  });
  g.putImageData(image, 0, 0);
}

let stage = 0,
  mode = null,
  previewTrace = null;
const checkpoints = [0, 10, 20, 30, 40, 50];
const stages = [
  [
    "Input state",
    "64",
    "Start with Gaussian noise. Later iterations reuse the preceding update.",
    "xₜ ∈ ℝ⁶⁴",
  ],
  [
    "Input linear",
    "64 → 128",
    "Project the noisy code into the hidden space. With a fixed seed the initial projection is identical across materials.",
    "h₀ = Wᵢₙ xₜ + bᵢₙ",
  ],
  ...[0, 1, 2].map((n) => [
    "Block " + n,
    "128 → 128",
    "Use time and material to scale and shift the normalized input, then add a learned correction. Expand block " +
      n +
      " below to inspect it.",
    "h" + (n + 1) + " = h" + n + " + F" + n + "(h" + n + ", time + material)",
  ]),
  [
    "Output linear",
    "128 → 64",
    "The last linear layer predicts the noise in the current state. Its output has the same size as the input code.",
    "ε̂ = Wₒᵤₜ h₃ + bₒᵤₜ",
  ],
  [
    "Clean estimate",
    "64",
    "Use the noise prediction to estimate the clean code. The sampler limits each coordinate to the range −4 to +4.",
    "x̂₀ = clip((xₜ − √(1 − ᾱₜ) ε̂) / √ᾱₜ, −4, 4)",
  ],
  [
    "DDIM update",
    "64",
    "Combine the clean estimate with a smaller noise contribution. This becomes the next input. At the final step the noise term vanishes.",
    "xₛ = √ᾱₛ x̂₀ + √(1 − ᾱₛ) ε̂   ·   s = t − 4",
  ],
];

function tile(title, subtitle, size, button = false) {
  const node = document.createElement(button ? "button" : "div");
  node.className = "tensor";
  node.innerHTML = "<strong></strong><canvas></canvas><small></small>";
  node.firstChild.textContent = title;
  node.lastChild.textContent = subtitle;
  const canvas = node.querySelector("canvas");
  canvas.width = size / 8;
  canvas.height = 8;
  return node;
}

function displayTensor(node, values) {
  const c = node.querySelector("canvas");
  paint(c, values);
  const min = Math.min(...values),
    max = Math.max(...values);
  node.title = "Range " + signed(min) + " to " + signed(max);
  c.onpointermove = (e) => {
    const rect = c.getBoundingClientRect();
    const col = Math.floor(((e.clientX - rect.left) * c.width) / rect.width);
    const row =
      c.height -
      1 -
      Math.floor(((e.clientY - rect.top) * c.height) / rect.height);
    const k = col + row * c.width;
    if (k >= 0 && k < values.length)
      c.title = "Index " + k + " · " + signed(values[k]);
  };
}

const cards = stages.map(([title, shape], i) => {
  const card = tile(
    i + 1 + " · " + title,
    shape,
    [0, 5, 6, 7].includes(i) ? 64 : 128,
    true,
  );
  card.onclick = () => {
    pauseTrace();
    stage = i;
    showTrace();
  };
  el("#flow").append(card);
  return card;
});
const conditions = ["Time", "Material", "Sum"].map((name) => {
  const card = tile(name, "128", 128);
  el("#conditions").append(card);
  return card;
});

const internal = [
  ["Input", "h"],
  ["LayerNorm", "u = LN(h)"],
  ["Scale", "γ"],
  ["Shift", "β"],
  ["Conditioned", "v = (1 + γ)u + β"],
  ["SiLU", "SiLU(v)"],
  ["Linear 1", "W₁ SiLU(v) + b₁"],
  ["SiLU", "SiLU again"],
  ["Linear 2", "Residual r"],
  ["Skip addition", "h + r"],
];
const internals = [0, 1, 2].map((i) => {
  const node = document.createElement("details");
  node.innerHTML =
    "<summary>Inside residual block " +
    i +
    '</summary><p>Scale and shift come from parallel halves of one projection. The shortcut carries the original input directly to the final addition.</p><div class="inside"></div>';
  el("#residuals").append(node);
  node.ontoggle = () => {
    if (node.open) showTrace();
  };
  const tiles = internal.map(([name, formula]) => {
    const card = tile(name, formula, 128);
    node.lastChild.append(card);
    return card;
  });
  return { node, tiles };
});

function branchTrace() {
  return inspector.trace[el("#branch").selectedIndex];
}
function decoded(frame) {
  if (!frame.spectrum) frame.spectrum = engine.decode(engine.unscale(frame.x));
  return frame.spectrum;
}

const snapshots = checkpoints.map((index) => {
  const button = document.createElement("button");
  button.innerHTML =
    '<canvas width="65" height="257"></canvas><span>t = ' +
    (200 - 4 * index) +
    "</span>";
  button.onclick = () => selectStep(index);
  el("#journey").append(button);
  return button;
});

function showTrace() {
  const index = +el("#step").value,
    trace = branchTrace();
  if (!trace?.length) return;
  const current = trace[index],
    frame = trace[Math.min(index, 49)];
  const end = index === 50;
  if (trace !== previewTrace) {
    snapshots.forEach((card, i) =>
      paint(card.firstChild, decoded(trace[checkpoints[i]]), 5, "log"),
    );
    previewTrace = trace;
  }
  snapshots.forEach((card, i) =>
    card.setAttribute("aria-pressed", checkpoints[i] === index),
  );
  el("#time").textContent = "t = " + current.t;
  el("#transition").textContent =
    (end ? "Last pass · " : "") + "t = " + frame.t + " → " + (frame.t - 4);
  const values = [
    frame.x,
    frame.projected,
    ...frame.hidden,
    frame.eps,
    frame.clean,
    frame.next,
  ];
  cards[0].firstChild.textContent =
    frame.t === 200 ? "1 · Gaussian noise" : "1 · Input state";
  cards.forEach((card, i) => {
    displayTensor(card, values[i]);
    card.setAttribute("aria-pressed", stage === i);
  });
  el("#stageTitle").textContent = cards[stage].firstChild.textContent;
  el("#stageText").textContent = stages[stage][2];
  el("#formula").textContent = stages[stage][3];
  el("#prev").disabled = stage === 0;
  el("#advance").disabled = stage === 7;
  el("#nextStep").disabled = end;
  el("#traceNote").textContent = end
    ? "The final code is in tile 8. The diagram retains the last pass at t = 4 because the network does not run at t = 0."
    : "Update " +
      (index + 1) +
      " of 50. Select a tile to inspect the operation. Hover over a cell for its value.";
  [frame.time, frame.material, frame.condition].forEach((a, i) =>
    displayTensor(conditions[i], a),
  );
  internals.forEach(({ node, tiles }, i) => {
    if (!node.open) return;
    const b = frame.blocks[i];
    [
      b.input,
      b.norm,
      b.gamma,
      b.beta,
      b.modulated,
      b.first,
      b.middle,
      b.second,
      b.residual,
      frame.hidden[i],
    ].forEach((a, j) => displayTensor(tiles[j], a));
  });
}

function pauseTrace() {
  clearInterval(inspector.interval);
  inspector.interval = null;
  mode = null;
  el("#run").textContent =
    +el("#step").value === 50 ? "Replay generation" : "Play generation";
  el("#auto").textContent = "Animate layers";
}

function selectStep(index) {
  pauseTrace();
  stop();
  el("#step").value = index;
  stage = index === 50 ? 7 : 0;
  showTrace();
}

function animate(kind) {
  if (mode === kind) {
    pauseTrace();
    return;
  }
  pauseTrace();
  stop();
  mode = kind;
  const layers = kind === "layers";
  if (layers) {
    if (stage === 7) stage = 0;
    el("#auto").textContent = "Pause layers";
  } else {
    if (+el("#step").value === 50) el("#step").value = 0;
    stage = 0;
    el("#run").textContent = "Pause";
  }
  showTrace();
  inspector.interval = setInterval(
    () => {
      if (layers) {
        stage++;
        if (stage === 7) pauseTrace();
      } else {
        el("#step").stepUp();
        if (+el("#step").value === 50) {
          stage = 7;
          pauseTrace();
        }
      }
      showTrace();
    },
    layers ? 1150 : 180,
  );
}
el("#auto").onclick = () => animate("layers");
el("#run").onclick = () => animate("generation");
el("#prev").onclick = () => {
  pauseTrace();
  stage = Math.max(0, stage - 1);
  showTrace();
};
el("#advance").onclick = () => {
  pauseTrace();
  stage = Math.min(7, stage + 1);
  showTrace();
};
el("#nextStep").onclick = () =>
  selectStep(Math.min(50, +el("#step").value + 1));
el("#step").oninput = () => selectStep(+el("#step").value);
el("#branch").onchange = () => selectStep(+el("#step").value);
el("#preview").onclick = () => {
  pauseTrace();
  if (timer) synthesize();
  const state = branchTrace()?.[+el("#step").value];
  if (state) play(false, engine.render(decoded(state), seed));
};

panel.ontoggle = () => {
  if (panel.open) refreshPanel();
  else pauseTrace();
};
el("#openNetwork").onclick = () => {
  panel.open = true;
  panel.scrollIntoView({ block: "start" });
};

function showCells() {
  if (!inspector.edited) return;
  const k = inspector.selected;
  Array.from(el("#cells").children).forEach((button, i) => {
    const v = inspector.edited[i];
    button.title = "z" + i + " = " + signed(v);
    button.setAttribute("aria-label", button.title);
    button.setAttribute("aria-pressed", i === k);
    button.style.backgroundColor = "rgb(" + colour(v).join(",") + ")";
    button.style.color = Math.abs(v) > 1.9 ? "white" : "#152b36";
    button.classList.toggle("off", inspector.zero.has(i));
    button.classList.toggle("adjusted", inspector.offset[i] !== 0);
  });
  el("#chosen").textContent = "z" + k;
  el("#number").textContent = signed(inspector.edited[k]);
  el("#values").textContent =
    "Mix " +
    signed(inspector.base[k]) +
    " · After sliders " +
    signed(inspector.input[k]);
  el("#delta").value = inspector.offset[k];
  el("#delta").disabled = inspector.zero.has(k);
  el("#zero").textContent = inspector.zero.has(k) ? "Enable" : "Set to zero";
  const n = inspector.offset.filter(
    (v, i) => v !== 0 || inspector.zero.has(i),
  ).length;
  el("#counts").textContent =
    n +
    " coordinate edits · " +
    inspector.muted.reduce((s, set) => s + set.size, 0) +
    " muted maps";
}

for (let i = 0; i < 64; i++) {
  const button = document.createElement("button");
  button.textContent = i;
  button.onclick = () => {
    inspector.selected = i;
    showCells();
  };
  el("#cells").append(button);
}
el("#delta").oninput = () => {
  inspector.offset[inspector.selected] = +el("#delta").value;
  change();
};
el("#zero").onclick = () => {
  const { zero, selected } = inspector;
  if (zero.has(selected)) zero.delete(selected);
  else zero.add(selected);
  change();
};
el("#undo").onclick = () => {
  inspector.zero.delete(inspector.selected);
  inspector.offset[inspector.selected] = 0;
  change();
};
function clearPanel() {
  inspector.zero.clear();
  inspector.offset.fill(0);
  inspector.muted.forEach((set) => set.clear());
}
el("#clearNetwork").onclick = () => {
  clearPanel();
  sliders.forEach((s) => (s.value = 0));
  change();
};
el("#restoreMaps").onclick = () => {
  inspector.muted.forEach((set) => set.clear());
  change();
};

function showMaps() {
  if (!inspector.layers) return;
  const level = el("#level").selectedIndex;
  const [count, h, width] = dimensions[level],
    area = h * width;
  const muted = inspector.muted[level];
  const maps = el("#maps");
  if (maps.dataset.level !== String(level)) {
    maps.replaceChildren();
    maps.dataset.level = level;
    for (let i = 0; i < count; i++) {
      const button = document.createElement("button"),
        c = document.createElement("canvas");
      c.width = width;
      c.height = h;
      button.append(c, document.createTextNode(String(i)));
      button.setAttribute("aria-label", "Mute map " + i);
      button.onclick = () => {
        if (muted.has(i)) muted.delete(i);
        else muted.add(i);
        change();
      };
      maps.append(button);
    }
  }
  const data = inspector.layers[level];
  const limit = Math.max(
    0.001,
    2.5 * Math.sqrt(data.reduce((s, v) => s + v * v, 0) / data.length),
  );
  el("#shape").textContent =
    count +
    " maps of " +
    h +
    " × " +
    width +
    (level ? " after SiLU." : " after reshaping.") +
    " Select a map to zero it or restore it.";
  Array.from(maps.children).forEach((button, i) => {
    const values = data.subarray(i * area, (i + 1) * area);
    paint(button.firstChild, values, limit);
    button.setAttribute("aria-pressed", muted.has(i));
    button.title =
      "Map " +
      i +
      " · " +
      signed(Math.min(...values)) +
      " to " +
      signed(Math.max(...values));
  });
  el("#mapInfo").textContent =
    muted.size +
    " muted here · colour scale ±" +
    limit.toFixed(3) +
    " (2.5 × layer RMS)";
}
el("#level").onchange = showMaps;

function refreshPanel() {
  if (!panel.open || !logs) return;
  showTrace();
  showCells();
  showMaps();
  const original = engine.decode(inspector.base);
  const diff = logs.map((v, i) => v - original[i]);
  const peak = diff.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  const rms = Math.sqrt(diff.reduce((s, v) => s + v * v, 0) / diff.length);
  const images = document.querySelectorAll(".ab canvas");
  paint(images[0], original, 5, "log");
  paint(images[1], logs, 5, "log");
  paint(images[2], diff, peak || 1);
  el("#diffNote").textContent =
    "0–512 ms · 0–8 kHz · Log magnitude 0–5. Difference scale ±" +
    peak.toFixed(3) +
    " · Blue decreases, orange increases · RMSE " +
    rms.toFixed(4);
}
el("#hearA").onclick = () => play(true);
el("#hearB").onclick = () => play(false);
el("#exportB").onclick = () => el("#save").click();

update();
setTimeout(synthesize, 10);
