"use strict";

const $ = (id) => document.getElementById(id);
const saved = Boolean(window.SAVED_COPY); // True in the online copy, which has no server behind it.
const NS = "http://www.w3.org/2000/svg";
let samples = null;
let kind = "ultrasound";
let shown = null;
const visible = { model: true, reference: true };

const TEXT = {
  ultrasound: {
    about: (n) => `${n} ultrasound images of breast lesions, drawn at random from patients the network never saw in training.`,
    reference: "Radiologist",
    region: "lesion",
    share: "image",
    explain: "Overlap (Dice) is 100% when the two outlines are identical. The network was trained on other patients.",
    own: "",
  },
  terahertz: {
    about: (n) => `${n} terahertz scans of tissue samples. Red is a strong signal. Each outline comes from a network that never saw that sample.`,
    reference: "Reference",
    region: "strong signal",
    share: "scan",
    explain: "Overlap (Dice) is 100% when the two outlines are identical. The reference is the area above 70% of the scan's own scale. It shows signal strength, not a diagnosis.",
    own: "Use a scan drawn with a blue to red colour scale. ",
  },
};

function el(tag, props = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "class") n.className = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  n.append(...children.flat().filter((c) => c != null && c !== false));
  return n;
}

function svg(tag, props = {}, ...children) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(props)) n.setAttribute(k, v);
  n.append(...children);
  return n;
}

async function get(name) {
  let r;
  try {
    r = await fetch(saved ? `data/${name}.json` : `api/${name}`);
  } catch {
    throw new Error("The app is not responding. Check that it is still running, then reload the page.");
  }
  if (!r.ok) throw new Error("The data could not be loaded.");
  return r.json();
}

const pct = (x, digits = 1) => `${(100 * x).toFixed(digits)}%`;

/* ------------------------------------------------------- the picture */

function outlineView(s, src) {
  const path = (list) => list.map((p) => `M${p.map((q) => q.join(" ")).join("L")}Z`).join("");
  const layers = ["reference", "model"].filter((k) => s[k] && s[k].length).map((k) => {
    const g = svg("g", { "data-layer": k }, svg("path", { class: "under", d: path(s[k]) }), svg("path", { class: k, d: path(s[k]) }));
    g.style.display = visible[k] ? "" : "none";
    return g;
  });
  return el("div", { class: kind === "terahertz" ? "picture light" : "picture" },
    el("img", { src, width: s.width, height: s.height, alt: s.title ? `${s.title}${s.detail ? `, ${s.detail}` : ""}` : "Your image" }),
    svg("svg", { viewBox: `0 0 ${s.width} ${s.height}`, "aria-hidden": "true" }, ...layers));
}

function keyView(s) {
  const row = (k, name) => {
    const box = el("input", { type: "checkbox", checked: visible[k], onchange: (e) => {
      visible[k] = e.target.checked;
      const g = document.querySelector(`[data-layer="${k}"]`);
      if (g) g.style.display = visible[k] ? "" : "none";
    } });
    return el("label", {}, box, svg("svg", { "aria-hidden": "true" }, svg("line", { x1: 2, y1: 6, x2: 28, y2: 6, stroke: `var(--${k})`, ...(k === "reference" ? { "stroke-dasharray": "5 4" } : {}) })), name);
  };
  return el("fieldset", { class: "keys", "aria-label": "Outlines shown" }, row("model", "Network"), s.reference ? row("reference", TEXT[kind].reference) : null);
}

function numbersView(s) {
  const t = TEXT[kind];
  const line = (name, value) => el("tr", {}, el("th", { scope: "row" }, name), el("td", {}, value));
  const rows = [];
  if (s.scores) rows.push(line("Overlap (Dice)", pct(s.scores.dice)), line("Overlap (IoU)", pct(s.scores.iou)));
  const share = s.reference ? t.share : "image";
  rows.push(line(`Size of ${t.region}, network`, `${pct(s.area.model)} of ${share}`));
  if (s.reference) rows.push(line(`Size of ${t.region}, ${t.reference.toLowerCase()}`, `${pct(s.area.reference)} of ${share}`));
  return el("table", { class: "numbers" }, el("tbody", {}, rows));
}

/** The picture as red, green and blue values. Transparent parts become white. */
async function readPicture(file) {
  let picture;
  try {
    picture = await createImageBitmap(file);
  } catch {
    throw new Error("This file is not a picture that can be read. Use PNG, JPEG, BMP or WebP.");
  }
  const { width, height } = picture;
  if (Math.max(width, height) > 6000) throw new Error("The picture is too large. The longest side can be 6000 pixels.");
  if (Math.min(width, height) < 32) throw new Error("The picture is too small. Each side needs at least 32 pixels.");
  const s = Math.min(1, 2048 / Math.max(width, height)), w = Math.round(width * s), h = Math.round(height * s);
  const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const c = canvas.getContext("2d", { willReadFrequently: true });
  c.fillStyle = "#fff";
  c.fillRect(0, 0, w, h);
  c.drawImage(picture, 0, 0, w, h);
  const rgba = c.getImageData(0, 0, w, h).data, rgb = new Uint8Array(w * h * 3);
  for (let i = 0; i < w * h; i++) rgb.set(rgba.subarray(4 * i, 4 * i + 3), 3 * i);
  return { rgb, w, h, width, height };
}

let worker = null;
let asks = 0;

/** Without a server, the network runs in the browser. See worker.js. */
async function outlineHere(file, which) {
  const p = await readPicture(file);
  worker ||= new Worker("worker.js");
  const id = ++asks;
  const d = await new Promise((done, fail) => {
    const failed = () => { worker = null; fail(new Error("The network could not be loaded. Check your connection, then try again.")); };
    worker.addEventListener("error", failed, { once: true });
    worker.addEventListener("message", function answer({ data }) {
      if (data.id !== id) return;
      worker.removeEventListener("message", answer);
      worker.removeEventListener("error", failed);
      if (data.error) { console.warn(data.error); failed(); } else done(data.result);
    });
    worker.postMessage({ id, kind: which, rgb: p.rgb, width: p.w, height: p.h }, [p.rgb.buffer]);
  });
  const fx = p.width / p.w, fy = p.height / p.h;
  return { ...d, width: p.width, height: p.height, model: d.model.map((l) => l.map(([x, y]) => [x * fx, y * fy])) };
}

async function outlineOnServer(file, which) {
  const form = new FormData();
  form.append("picture", file);
  let r;
  try {
    r = await fetch(`api/outline/${which}`, { method: "POST", body: form });
  } catch {
    throw new Error("The app is not responding. Check that it is still running, then try again.");
  }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : "The image could not be read.");
  return d;
}

function ownView() {
  const note = el("p", {}, TEXT[kind].own + (saved ? "Your image stays on this device. The first time, the network has to load (about 14 MB)." : "The outline is drawn on this computer. The image is not stored."));
  const label = el("label", { for: "file" }, "Use your own image");
  const input = el("input", { type: "file", id: "file", accept: `image/png,image/jpeg,image/bmp,image/webp${saved ? "" : ",image/tiff"}` });
  input.addEventListener("change", async () => {
    const file = input.files[0];
    if (!file) return;
    const asked = kind;
    label.setAttribute("aria-disabled", "true");
    label.textContent = "Drawing the outline";
    try {
      const d = await (saved ? outlineHere : outlineOnServer)(file, asked);
      if (kind !== asked) return;
      document.querySelectorAll("#names a").forEach((a) => a.removeAttribute("aria-current"));
      shown = null;
      draw({ ...d, title: "Your image", detail: file.name }, URL.createObjectURL(file));
    } catch (err) {
      note.textContent = err.message;
      note.className = "error";
      label.removeAttribute("aria-disabled");
      label.textContent = "Use your own image";
      input.value = "";
    }
  });
  return el("div", { class: "own" }, input, label, note);
}

function draw(s, src) {
  const found = s.model.length > 0;
  $("view").replaceChildren(...[
    el("h2", {}, s.title),
    s.detail ? el("p", { class: "detail" }, s.detail) : null,
    el("div", { class: "work" }, outlineView(s, src),
      el("div", {}, keyView(s), found ? null : el("p", { style: "margin-bottom:1rem" }, `The network found no ${TEXT[kind].region} in this image.`), numbersView(s),
        s.scores ? el("p", { class: "explain" }, TEXT[kind].explain) : null, ownView())),
  ].filter(Boolean));
}

/* ---------------------------------------------------------- the list */

function drawList() {
  const list = samples[kind];
  $("about").textContent = TEXT[kind].about(list.length);
  $("names").replaceChildren(...list.map((s) => el("li", {}, el("a", { href: `#/${kind}/${s.name}`, "data-name": s.name },
    el("img", { src: `pictures/${kind}/${s.file}`, alt: "", loading: "lazy", width: 52, height: 52 }),
    el("span", {}, s.title, el("span", {}, s.detail ? s.detail.split(",")[0] : null))))));
  $("names").scrollTop = 0;
}

/* ----------------------------------------------------- the benchmark */

const cell = (v) => el("td", {}, pct(v.mean), el("small", {}, `${pct(v.low)} to ${pct(v.high)}`));

function table(caption, head, rows) {
  return el("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": caption }, el("table", {}, el("caption", {}, caption),
    el("thead", {}, el("tr", {}, head.map((h) => el("th", { scope: "col" }, h)))),
    el("tbody", {}, rows.map((r) => el("tr", { class: r.ours ? "ours" : null }, el("th", { scope: "row" }, r.name), r.cells)))));
}

const HEAD = ["Method", "Overlap (Dice)", "Overlap (IoU)", "Precision", "Recall"];
const NOTE = "Range in small print: 95% confidence interval";
const four = (m) => [cell(m.dice), cell(m.iou), cell(m.precision), cell(m.recall)];

/** How the scores of the single images are spread. */
function spreadView(values) {
  const bins = Array(10).fill(0);
  values.forEach((v) => bins[Math.min(9, Math.floor(v * 10))]++);
  const top = Math.max(...bins);
  const W = 600, H = 150, w = W / 10;
  const g = svg("svg", { viewBox: `0 -16 ${W} ${H + 40}`, role: "img", "aria-label": `Images per overlap range: ${bins.map((b, i) => `${i * 10} to ${i * 10 + 10}%: ${b}`).join(", ")}` });
  bins.forEach((b, i) => {
    const h = (b / top) * H;
    g.append(svg("rect", { x: i * w + 1, y: H - h, width: w - 2, height: h }), svg("text", { x: i * w + w / 2, y: H - h - 5, "text-anchor": "middle" }, String(b)));
  });
  g.append(svg("line", { x1: 0, x2: W, y1: H, y2: H }));
  for (let i = 0; i <= 10; i += 2) g.append(svg("text", { x: i * w, y: H + 17, "text-anchor": i === 0 ? "start" : i === 10 ? "end" : "middle" }, `${i * 10}%`));
  return el("div", { class: "spread" }, el("p", {}, "Number of images by overlap (Dice) with the radiologist"), g);
}

function benchmarkView(b) {
  const out = [el("h2", {}, "Benchmark"), el("p", {}, "The network is always tested on patients or tissue samples that it did not see in training. Overlap compares the two outlines. Precision is the share of the network's area that is correct, and recall is the share of the reference area that it found.")];
  const { ultrasound: u, terahertz: t } = b;
  if (u) {
    out.push(el("section", {}, el("h2", {}, "Ultrasound"),
      el("p", {}, `${u.unet.images.toLocaleString("en")} images of ${u.unet.groups.toLocaleString("en")} patients, compared with outlines drawn by radiologists. Five rounds, with the test split published by the dataset's authors.`),
      table(NOTE, HEAD, [
        { name: "Threshold method, no learning", cells: four(u.rule) },
        { name: "This network", ours: true, cells: four(u.unet) },
        ...Object.entries(u.by_pathology).map(([k, m]) => ({ name: `This network, ${k} lesions (${m.images.toLocaleString("en")})`, cells: four(m) })),
      ]),
      spreadView(u.per_image_dice),
      el("ul", { class: "notes" }, el("li", {}, `Half of the images score above ${pct(u.unet.median_dice)}. In ${u.per_image_dice.filter((v) => v === 0).length} images the network missed the lesion completely.`), el("li", {}, `The five rounds scored between ${pct(Math.min(...Object.values(u.by_fold)))} and ${pct(Math.max(...Object.values(u.by_fold)))}.`))));
  }
  if (t) {
    out.push(el("section", {}, el("h2", {}, "Terahertz"),
      el("p", {}, `${t.unet.images} scans of ${t.unet.groups} tissue samples. Nine rounds, each tested on a sample that was left out of the training.`),
      table(NOTE, HEAD, [
        { name: "Colour rule from the first version", cells: four(t.rule) },
        { name: "This network", ours: true, cells: four(t.unet) },
      ]),
      el("ul", { class: "notes" },
        el("li", {}, "The reference is computed from the scan: the area where the signal is above 70% of its own scale. No pathologist has marked these scans, so this measures how well the network finds strong signal, not cancer."),
        el("li", {}, "Nine samples is a small number, which is why the ranges are wide."))));
  }
  $("benchmark").replaceChildren(...out);
}

/* ----------------------------------------------------------- pages */

async function route() {
  const [page, name] = location.hash.replace(/^#\/?/, "").split("/");
  const onBenchmark = page === "benchmark";
  const next = page === "terahertz" ? "terahertz" : "ultrasound";
  $("images").hidden = onBenchmark;
  $("benchmark").hidden = !onBenchmark;
  document.querySelectorAll("nav a").forEach((a) => a.dataset.page === (onBenchmark ? "benchmark" : next) ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  document.title = `${onBenchmark ? "Benchmark" : next === "terahertz" ? "Terahertz" : "Ultrasound"} | Breast Image Segmentation`;
  try {
    if (onBenchmark) {
      window.scrollTo(0, 0);
      if (!$("benchmark").childElementCount) benchmarkView(await get("benchmark"));
      return;
    }
    if (!samples) samples = await get("samples");
    if (kind !== next || !$("names").childElementCount) {
      kind = next;
      shown = null;
      drawList();
    }
    const s = samples[kind].find((x) => x.name === name) || samples[kind][0];
    if (s === shown) return;
    shown = s;
    document.querySelectorAll("#names a").forEach((a) => a.dataset.name === s.name ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current"));
    draw(s, `pictures/${kind}/${s.file}`);
  } catch (err) {
    (onBenchmark ? $("benchmark") : $("view")).replaceChildren(el("p", { class: "error" }, err.message));
  }
}

window.addEventListener("hashchange", route);
route();
