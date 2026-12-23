"use strict";

/* The online copy of the app has no server, so this file does the work of breastseg/predict.py
   in the visitor's own browser. It runs apart from the page, which stays usable meanwhile. */

const SIZE = 256;
const MASK_SIDE = 1024; // The outline is traced at this size at most, then scaled to the picture.
const sessions = {};

/** Average of the covered pixels when shrinking, straight lines between pixels when growing. */
function weights(from, to) {
  const scale = from / to, out = [];
  for (let i = 0; i < to; i++) {
    const w = [];
    if (scale > 1) {
      const a = i * scale, b = Math.min(from, a + scale);
      for (let j = Math.floor(a); j < b - 1e-9; j++) w.push([j, (Math.min(b, j + 1) - Math.max(a, j)) / (b - a)]);
    } else {
      const at = Math.min(from - 1, Math.max(0, (i + 0.5) * scale - 0.5)), j = Math.floor(at), t = at - j;
      w.push([j, 1 - t]);
      if (t > 0) w.push([j + 1, t]);
    }
    out.push(w);
  }
  return out;
}

function resize(data, w, h, channels, nw, nh) {
  const across = weights(w, nw), down = weights(h, nh);
  const half = new Float32Array(nw * h * channels), out = new Float32Array(nw * nh * channels);
  for (let y = 0; y < h; y++) for (let x = 0; x < nw; x++) for (const [j, t] of across[x]) for (let c = 0; c < channels; c++) half[(y * nw + x) * channels + c] += t * data[(y * w + j) * channels + c];
  for (let y = 0; y < nh; y++) for (const [j, t] of down[y]) for (let i = 0; i < nw * channels; i++) out[y * nw * channels + i] += t * half[j * nw * channels + i];
  return out;
}

/** Follow the border of every region and hole. Returns closed lists of points. */
function trace(mask, w, h) {
  const inside = (x, y) => x >= 0 && y >= 0 && x < w && y < h && mask[y * w + x];
  const W = w + 1, open = new Uint8Array(W * (h + 1)); // Bit d: a border leaves this corner in direction d.
  const DX = [1, 0, -1, 0], DY = [0, 1, 0, -1];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!mask[y * w + x]) continue;
    if (!inside(x, y - 1)) open[y * W + x] |= 1;
    if (!inside(x + 1, y)) open[y * W + x + 1] |= 2;
    if (!inside(x, y + 1)) open[(y + 1) * W + x + 1] |= 4;
    if (!inside(x - 1, y)) open[(y + 1) * W + x] |= 8;
  }
  const loops = [];
  for (let start = 0; start < open.length; start++) {
    while (open[start]) {
      let at = start, d = [0, 1, 2, 3].find((k) => open[start] & (1 << k));
      const points = [];
      let area = 0;
      do {
        open[at] &= ~(1 << d);
        const x = at % W, y = (at - x) / W, x2 = x + DX[d], y2 = y + DY[d];
        area += x * y2 - x2 * y;
        points.push([(x + x2) / 2, (y + y2) / 2]);
        at = y2 * W + x2;
        const turn = [(d + 3) % 4, d, (d + 1) % 4].find((k) => open[at] & (1 << k));
        if (turn === undefined) break;
        d = turn;
      } while (at !== start || points.length < 4);
      loops.push({ points, area: Math.abs(area) / 2 });
    }
  }
  return loops;
}

/** Leave out points that lie on a nearly straight line (Douglas-Peucker). */
function simplify(points, most) {
  const keep = new Uint8Array(points.length), stack = [[0, points.length - 1]];
  keep[0] = keep[points.length - 1] = 1;
  while (stack.length) {
    const [a, b] = stack.pop(), [ax, ay] = points[a], [bx, by] = points[b], length = Math.hypot(bx - ax, by - ay);
    let far = 0, at = -1;
    for (let i = a + 1; i < b; i++) {
      const [x, y] = points[i];
      const d = length ? Math.abs((bx - ax) * (ay - y) - (ax - x) * (by - ay)) / length : Math.hypot(x - ax, y - ay);
      if (d > far) { far = d; at = i; }
    }
    if (far > most) { keep[at] = 1; stack.push([a, at], [at, b]); }
  }
  return points.filter((_, i) => keep[i]);
}

async function session(kind) {
  if (!self.ort) {
    importScripts("ort/ort.wasm.min.js");
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL("ort/", self.location.href).href;
  }
  sessions[kind] ||= ort.InferenceSession.create(`network/${kind}.onnx`, { executionProviders: ["wasm"] });
  try {
    return await sessions[kind];
  } catch (err) {
    delete sessions[kind];
    throw err;
  }
}

/** The picture as red, green, blue values from 0 to 255, to the outline and its share of the picture. */
async function outline(kind, rgb, w, h) {
  const q = SIZE / Math.max(w, h), nw = Math.max(1, Math.round(w * q)), nh = Math.max(1, Math.round(h * q));
  const small = resize(rgb, w, h, 3, nw, nh);
  const left = Math.floor((SIZE - nw) / 2), top = Math.floor((SIZE - nh) / 2), area = SIZE * SIZE;
  const input = new Float32Array(3 * area).fill(kind === "ultrasound" ? -1 : 1);
  for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
    const i = 3 * (y * nw + x), o = (y + top) * SIZE + x + left;
    let v = [Math.round(small[i]), Math.round(small[i + 1]), Math.round(small[i + 2])];
    if (kind === "ultrasound") v = Array(3).fill(Math.round(0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2]));
    for (let c = 0; c < 3; c++) input[c * area + o] = v[c] / 127.5 - 1;
  }
  const net = await session(kind);
  const { probability } = await net.run({ picture: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
  const cut = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) cut.set(probability.data.subarray((y + top) * SIZE + left, (y + top) * SIZE + left + nw), y * nw);
  const s = Math.min(1, MASK_SIDE / Math.max(w, h)), mw = Math.max(1, Math.round(w * s)), mh = Math.max(1, Math.round(h * s));
  const mask = resize(cut, nw, nh, 1, mw, mh).map((p) => (p > 0.5 ? 1 : 0));
  const loops = trace(mask, mw, mh).filter((l) => l.area >= 0.0002 * mw * mh);
  const round = (v) => Math.round(v * 10) / 10;
  return {
    width: w, height: h,
    model: loops.map((l) => simplify(l.points, 0.6).map(([x, y]) => [round((x * w) / mw), round((y * h) / mh)])),
    area: { model: mask.reduce((a, b) => a + b, 0) / mask.length },
  };
}

self.onmessage = async ({ data: { id, kind, rgb, width, height } }) => {
  try {
    self.postMessage({ id, result: await outline(kind, rgb, width, height) });
  } catch (err) {
    self.postMessage({ id, error: String((err && err.message) || err) });
  }
};
