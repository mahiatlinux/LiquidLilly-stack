// An ink ribbon made of narrow, irregular trails of grain. The mic envelope
// travels through the same field as the slow idle motion.
const wave = (() => {
  const canvas = document.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const noise = new Float32Array(1 << 18);
  for (let i = 0; i < noise.length; i++) noise[i] = Math.random();
  const mask = noise.length - 1;
  const bell = new Float32Array(1024);
  for (let i = 0; i < bell.length; i++) bell[i] = Math.exp((-i * i) / 110000);

  let field,
    last = 0,
    t = 0,
    target = 0,
    volume = 0,
    live = false;
  const trail = new Float32Array(64);
  function resize() {
    const ratio = Math.max(1.5, Math.min(2, devicePixelRatio));
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round(canvas.clientHeight * ratio);
    field = ctx.createImageData(canvas.width, canvas.height);
    render();
  }
  function render() {
    const { width: w, height: h, data } = field;
    const { sin, cos, abs, min, max } = Math;
    const a = live ? 0.24 + 1.15 * volume : 1;
    const drift = sin(t * 0.8) * 0.34;
    for (let x = 0; x < w; x++) {
      const u = x / w,
        v = u * 12 - 1.4 + drift;
      const i = Math.floor(u * 63);
      const sample = trail[i] + (trail[i + 1] - trail[i]) * (u * 63 - i);
      const taper = min(1, 5 * u, 5 * (1 - u));
      const amplitude = taper * (live ? min(1, a * 0.54 + sample * 0.76) : 1);
      const seed = x * 379;
      const grain = noise[seed & mask] - 0.5;
      const crest =
        -0.21 * cos(v - 0.42) +
        0.055 * sin(2.25 * v + t) +
        0.045 * sin(3.25 * v - t * 0.9);
      const bend =
        0.12 * sin(v + 0.21 + t * 0.8) + 0.115 * sin(1.68 * v - t * 0.6);
      const center = h * (0.5 + amplitude * crest + 0.02 * grain);
      const edge =
        h * (0.5 + amplitude * (bend * 0.65 + crest * 0.35) + 0.04 * grain);
      const thickness = 0.3 + 0.7 * min(1, amplitude);
      const spread =
        h * thickness * (0.102 + 0.03 * sin(2 * v - t * 0.8) + 0.046 * grain);
      const haze =
        h * thickness * (0.133 + 0.055 * cos(v * 1.9 + t) + 0.095 * grain);
      const start = max(
        0,
        Math.floor(min(center - spread * 3, edge - haze * 3)),
      );
      const end = min(h, Math.ceil(max(center + spread * 3, edge + haze * 3)));
      let index = 4 * x + 3;
      for (let y = 0; y < start; y++, index += 4 * w) data[index] = 0;
      for (let y = start; y < end; y++, index += 4 * w) {
        const k = abs(((y - center) * 340) / spread) | 0;
        const j = abs(((y - edge) * 340) / haze) | 0;
        const density =
          (k < 1024 ? 1.22 * bell[k] : 0) + (j < 1024 ? 0.62 * bell[j] : 0);
        const strand = noise[((x + (y >> 5)) * 937 + (y >> 3)) & mask];
        const dot = noise[(seed + ((y + t * 7) | 0) * 17) & mask];
        const ink = density * (0.85 + 0.32 * strand) - dot * 0.9;
        data[index] = ink <= 0 ? 0 : min(225, ink * 510);
      }
      for (let y = end; y < h; y++, index += 4 * w) data[index] = 0;
    }
    ctx.putImageData(field, 0, 0);
  }
  function tick(now) {
    requestAnimationFrame(tick);
    if (now - last < (reduced.matches ? 160 : 32)) return;
    const dt = Math.min(0.1, (now - last) * 0.001);
    last = now;
    volume += (target - volume) * (target > volume ? 0.55 : 0.16);
    trail.copyWithin(1, 0, 63);
    trail[0] = volume;
    if (!reduced.matches) t += dt * (0.62 + 2.6 * volume);
    if (live || !reduced.matches) render();
  }
  new ResizeObserver(resize).observe(canvas);
  resize();
  requestAnimationFrame(tick);
  return {
    level(rms) {
      target = Math.min(1, Math.sqrt(Math.max(0, rms - 0.0015) * 32));
    },
    setLive(value) {
      live = value;
      target = volume = 0;
      trail.fill(0);
      render();
    },
  };
})();
