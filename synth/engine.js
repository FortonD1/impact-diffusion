function createEngine(model) {
  const w = {};
  for (const [name, text] of Object.entries(model.weights)) {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    w[name] = new Float32Array(bytes.buffer);
  }

  function random(seed) {
    let n = seed | 0;
    return () => {
      n = (n + 0x6d2b79f5) | 0;
      let t = Math.imul(n ^ (n >>> 15), 1 | n);
      t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function noise(seed) {
    const rng = random(seed);
    return Float64Array.from(
      { length: 64 },
      () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng()),
    );
  }

  const silu = (x) => x / (1 + Math.exp(-x));
  function linear(x, key) {
    const matrix = w[key + ".weight"],
      out = new Float64Array(w[key + ".bias"]);
    let k = 0;
    for (let i = 0; i < out.length; i++) {
      let sum = out[i];
      for (let j = 0; j < x.length; j++) sum += matrix[k++] * x[j];
      out[i] = sum;
    }
    return out;
  }

  const times = new Map();
  function predict(input, t, label, hidden, frame) {
    if (!times.has(t)) {
      const angles = Array.from(w.freq, (f) => f * t);
      const embedding = angles.map(Math.cos).concat(angles.map(Math.sin));
      times.set(t, linear(linear(embedding, "time.0").map(silu), "time.2"));
    }
    const h = times
      .get(t)
      .map((v, i) => v + w["label.weight"][128 * label + i]);
    let x = linear(input, "input");
    if (frame) {
      frame.projected = x;
      frame.time = times.get(t);
      frame.material = w["label.weight"].slice(label * 128, (label + 1) * 128);
      frame.condition = h;
      frame.blocks = [];
    }
    for (let b = 0; b < 3; b++) {
      const key = "blocks." + b + ".";
      const ab = linear(h, key + "cond");
      const mean = x.reduce((s, v) => s + v, 0) / 128;
      const std = Math.sqrt(
        1e-5 + x.reduce((s, v) => s + (v - mean) ** 2, 0) / 128,
      );
      const norm = x.map(
        (v, i) =>
          ((v - mean) / std) * w[key + "norm.weight"][i] +
          w[key + "norm.bias"][i],
      );
      const gamma = ab.slice(0, 128),
        beta = ab.slice(128);
      const modulated = norm.map((v, i) => v * (1 + gamma[i]) + beta[i]);
      const first = modulated.map(silu);
      const middle = linear(first, key + "net.1");
      const second = middle.map(silu);
      const residual = linear(second, key + "net.3");
      if (frame)
        frame.blocks.push({
          input: x,
          norm,
          gamma,
          beta,
          modulated,
          first,
          middle,
          second,
          residual,
        });
      x = x.map((v, i) => v + residual[i]);
      if (hidden) hidden.push(x);
    }
    return linear(x, "output");
  }

  function sample(seed, label, trace) {
    let x = noise(seed);
    for (let t = 200; t > 0; t -= 4) {
      const hidden = trace ? [] : null;
      const frame = trace ? { t, x, hidden } : null;
      const eps = predict(x, t, label, hidden, frame),
        a = w.alpha[t],
        next = w.alpha[t - 4];
      const clean = x.map((v, i) =>
        Math.max(
          -4,
          Math.min(4, (v - Math.sqrt(1 - a) * eps[i]) / Math.sqrt(a)),
        ),
      );
      x = clean.map(
        (v, i) => Math.sqrt(next) * v + Math.sqrt(1 - next) * eps[i],
      );
      if (trace)
        trace.push({
          ...frame,
          eps,
          clean,
          next: x,
          alpha: a,
          nextAlpha: next,
        });
    }
    if (trace) trace.push({ t: 0, x, hidden: [] });
    return unscale(x);
  }

  function unscale(x) {
    return x.map((v, i) => v * w.scale[i] + w.mean[i]);
  }

  function upsample(input, key, h, b, activate) {
    const weights = w[key + ".weight"],
      bias = w[key + ".bias"];
    const H = 2 * h - 1,
      B = 2 * b - 1,
      size = H * B;
    const out = new Float64Array(bias.length * size);
    for (let j = 0; j < bias.length; j++)
      out.fill(bias[j], j * size, (j + 1) * size);
    for (let c = 0; c < input.length / (h * b); c++) {
      for (let j = 0; j < bias.length; j++) {
        const kernel = (c * bias.length + j) * 9;
        for (let r = 0; r < h; r++) {
          for (let col = 0; col < b; col++) {
            const v = input[(c * h + r) * b + col];
            for (let u = 0; u < 3; u++) {
              const y = 2 * r + u - 1;
              if (y < 0 || y >= H) continue;
              for (let a = 0; a < 3; a++) {
                const x = 2 * col + a - 1;
                if (x >= 0 && x < B)
                  out[j * size + y * B + x] += v * weights[kernel + 3 * u + a];
              }
            }
          }
        }
      }
    }
    return activate ? out.map(silu) : out;
  }

  function decode(z, layers = null, muted = null) {
    function stage(data, level, size) {
      if (muted)
        for (const channel of muted[level]) {
          data.fill(0, channel * size, (channel + 1) * size);
        }
      if (layers) layers.push(data);
      return data;
    }
    const dense = stage(linear(z, "decoder.0"), 0, 27);
    const first = stage(upsample(dense, "decoder.2", 9, 3, true), 1, 85);
    const second = stage(upsample(first, "decoder.4", 17, 5, true), 2, 297);
    const packed = upsample(second, "decoder.6", 33, 9, false);
    const logs = new Float64Array(w.center);
    for (let f = 0; f < 257; f++)
      for (let t = 0; t < 65; t++) {
        const channel = (f % 4) * 4 + (t % 4);
        logs[f * 65 + t] += packed[(channel * 65 + (f >> 2)) * 17 + (t >> 2)];
      }
    return logs;
  }

  const cos = Float64Array.from({ length: 512 }, (_, i) =>
    Math.cos((i * Math.PI) / 256),
  );
  const sin = Float64Array.from({ length: 512 }, (_, i) =>
    Math.sin((i * Math.PI) / 256),
  );
  const win = cos.map((v) => 0.5 - 0.5 * v);
  const reverse = Array.from({ length: 512 }, (_, i) =>
    parseInt(i.toString(2).padStart(9, "0").split("").reverse().join(""), 2),
  );

  function fft(re, im, inverse) {
    for (let i = 0; i < 512; i++) {
      const j = reverse[i];
      if (i < j) {
        const a = re[i],
          b = im[i];
        re[i] = re[j];
        im[i] = im[j];
        re[j] = a;
        im[j] = b;
      }
    }
    for (let n = 2; n <= 512; n *= 2) {
      const half = n / 2;
      for (let i = 0; i < 512; i += n)
        for (let k = 0; k < half; k++) {
          const j = i + k,
            l = j + half,
            index = (k * 512) / n;
          const c = cos[index],
            s = inverse ? sin[index] : -sin[index];
          const a = c * re[l] - s * im[l],
            b = c * im[l] + s * re[l];
          re[l] = re[j] - a;
          im[l] = im[j] - b;
          re[j] += a;
          im[j] += b;
        }
    }
  }

  function render(logs, seed, iterations = 32) {
    const rng = random(seed ^ 0x5da72011);
    const mag = logs.map((v) => Math.expm1(Math.min(7.8, Math.max(0, v))) / 10);
    const phase = mag.map(() => 2 * Math.PI * rng());
    const real = phase.map((p, i) => mag[i] * Math.cos(p)),
      imag = phase.map((p, i) => mag[i] * Math.sin(p));
    const re = new Float64Array(512),
      im = new Float64Array(512);
    const signal = new Float64Array(8704),
      weight = new Float64Array(8704);
    for (let t = 0; t < 65; t++)
      for (let i = 0; i < 512; i++) weight[128 * t + i] += win[i] ** 2;
    for (let pass = 0; pass <= iterations; pass++) {
      signal.fill(0);
      for (let t = 0; t < 65; t++) {
        for (let f = 0; f < 512; f++) {
          const index = (f <= 256 ? f : 512 - f) * 65 + t;
          re[f] = real[index];
          im[f] = f <= 256 ? imag[index] : -imag[index];
        }
        fft(re, im, true);
        for (let i = 0; i < 512; i++)
          signal[t * 128 + i] += (re[i] * win[i]) / 512;
      }
      signal.fill(0, 0, 256);
      signal.fill(0, 8448);
      for (let i = 256; i < 8448; i++) signal[i] /= weight[i];
      if (pass === iterations) break;
      for (let t = 0; t < 65; t++) {
        im.fill(0);
        for (let i = 0; i < 512; i++) re[i] = signal[128 * t + i] * win[i];
        fft(re, im, false);
        for (let f = 0; f <= 256; f++) {
          const index = f * 65 + t;
          const scale =
            mag[index] /
            Math.max(1e-10, Math.sqrt(re[f] * re[f] + im[f] * im[f]));
          real[index] = re[f] * scale;
          imag[index] = im[f] * scale;
        }
      }
    }
    const audio = signal.slice(256, 8448);
    const peak = audio.reduce((s, v) => Math.max(s, Math.abs(v)), 1e-8);
    return audio.map((v) => (0.9 * v) / peak);
  }

  function wav(audio) {
    const data = new ArrayBuffer(44 + audio.length * 2),
      view = new DataView(data);
    function word(i, s) {
      for (let j = 0; j < s.length; j++) view.setUint8(i + j, s.charCodeAt(j));
    }
    word(0, "RIFF");
    word(8, "WAVEfmt ");
    word(36, "data");
    for (const [i, n] of [
      [4, data.byteLength - 8],
      [16, 16],
      [24, 16000],
      [28, 32000],
      [40, data.byteLength - 44],
    ])
      view.setUint32(i, n, true);
    for (const [i, n] of [
      [20, 1],
      [22, 1],
      [32, 2],
      [34, 16],
    ])
      view.setUint16(i, n, true);
    audio.forEach((v, i) =>
      view.setInt16(44 + 2 * i, Math.round(v * 32767), true),
    );
    return data;
  }

  function mix(codes, weights, edits) {
    const z = codes[0].map((_, i) =>
      codes.reduce((s, c, k) => s + weights[k] * c[i], 0),
    );
    model.axes.forEach(({ index, scale }, i) => (z[index] += scale * edits[i]));
    return z;
  }
  return {
    sample,
    unscale,
    decode,
    render,
    wav,
    mix,
    noise,
    random,
    axes: model.axes,
  };
}
