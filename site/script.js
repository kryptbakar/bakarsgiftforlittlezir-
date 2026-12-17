"use strict";

/* The words are in story.js. This file makes them move. */

const HOLD_SECONDS = 2.2;               // how long finished handwriting stays

/* ---------- shared with lily_bouquet.py / render_web.py ---------- */

const SHAPES = {
  phone: { w: 1080, h: 2340, view: 6.7 },
  desktop: { w: 2560, h: 1440, view: 17.0 },
};
const TAU = Math.PI * 2;
const CAMERA = 17, CENTER = 1.05, TILT = 30 * Math.PI / 180;
const INTRO = 4, LOOP = 11, TURNS = 1.3, FLAPS = 30, SPAN = 1.35;
const CELL_W = 6, CELL_H = 10;          // one letter, in video pixels
const WHITE = [255, 242, 248], PINK = [250, 98, 168], DEEP = [214, 14, 100];
const PAPER = [246, 164, 184], SUNLIGHT = [255, 214, 140], DUST = [150, 226, 255], FRESH = [255, 244, 248];
const WING_LIGHT = [120, 222, 255], WING_BLUE = [26, 120, 246], WING_EDGE = [22, 34, 84];
const KEY = unit([-0.50, 0.68, 0.54]);

/* ---------- small maths ---------- */

function unit(v) { const n = Math.hypot(...v) || 1; return v.map(x => x / n); }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function clamp(x, lo, hi) { return Math.min(hi, Math.max(lo, x)); }
function smooth(lo, hi, x) { x = clamp((x - lo) / (hi - lo), 0, 1); return x * x * (3 - 2 * x); }
function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
function css(c, a = 1) { return `rgb(${c[0] | 0} ${c[1] | 0} ${c[2] | 0} / ${a})`; }
function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) {
    if (x <= xs[i]) return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  }
  return ys[ys.length - 1];
}
function gauss() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(TAU * Math.random()); }
function hermite(p0, v0, p1, v1, seconds, u) {
  const u2 = u * u, u3 = u2 * u;
  return p0.map((_, k) => (2 * u3 - 3 * u2 + 1) * p0[k] + (u3 - 2 * u2 + u) * seconds * v0[k]
    + (3 * u2 - 2 * u3) * p1[k] + (u3 - u2) * seconds * v1[k]);
}

/* ---------- page ---------- */

const $ = id => document.getElementById(id);
const sky = $("sky"), ctx = sky.getContext("2d");
const button = $("button");
const tall = matchMedia("(max-aspect-ratio: 4/5)");
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const settled = document.createElement("canvas"), settledCtx = settled.getContext("2d");

let film = null, upcoming = null, bloom, loop;       // this scene's videos, and the next one's
let script;               // the lines being written
let then = null;          // what happens once the scene is there
let view;                 // size of the screen and how the video is fitted to it
let words;                // the letters, as cells
let flight;               // when and where the butterfly goes
let clock = 0, last = 0, frame = 0;
let leaveAt = Infinity, videoAt = Infinity;
let videoShown = false, blocked = false, asking = false, act = "words";   // words -> bloom -> loop

function shapeName() { return tall.matches ? "phone" : "desktop"; }

function measureView() {
  const shape = SHAPES[shapeName()];
  const w = innerWidth, h = innerHeight, dpr = Math.min(devicePixelRatio || 1, 2);
  const fit = Math.max(w / shape.w, h / shape.h);
  view = { w, h, dpr, fit, focal: fit * shape.w * CAMERA / shape.view };
  for (const c of [sky, settled]) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
}

// Bouquet space <-> screen, with the same camera as the Python scene.
function toView([x, y, z]) {
  const c = Math.cos(TILT), s = Math.sin(TILT);
  return [x, y * c - z * s, y * s + z * c];
}
function toScreen(p) {
  const [x, y, z] = toView(p), k = view.focal / (CAMERA - z);
  return [view.w / 2 + k * x, view.h / 2 - k * (y + CENTER)];
}
function toWorld(sx, sy) {
  const k = view.focal / CAMERA, c = Math.cos(TILT), s = Math.sin(TILT);
  const x = (sx - view.w / 2) / k, y = (view.h / 2 - sy) / k - CENTER;
  return [x, y * c, -y * s];
}

/* ---------- the butterfly (Butterfly class in lily_bouquet.py) ---------- */

const wing = (() => {
  const half = SPAN / 2, step = 0.022, points = [];
  for (let gx = step; gx < 1.1; gx += step) {
    for (let gz = -1.1; gz < 1.1; gz += step) {
      const r = Math.hypot(gx, gz), a = Math.atan2(gz, gx) * 180 / Math.PI;
      const limit = Math.max(
        interp(a, [-12, 2, 22, 42, 58, 72], [0.40, 0.74, 0.96, 1.08, 0.80, 0.0]),
        interp(a, [-84, -70, -48, -28, -8, 6], [0.0, 0.55, 0.80, 0.80, 0.66, 0.0]));
      if (r >= limit) continue;
      const q = r / limit;
      let color = mix(WING_LIGHT, WING_BLUE, smooth(0.10, 0.62, q));
      color = mix(color, WING_EDGE, smooth(0.80, 0.88, q));
      if (Math.sin(a * 0.42) > 0.75) color = mix(color, [230, 240, 255], smooth(0.90, 0.93, q));
      points.push({ x: gx * half, z: gz * half, color });
    }
  }
  return points;
})();
const body = (() => {
  const half = SPAN / 2, points = [];
  const line = (a, b, n) => {
    for (let i = 0; i <= n; i++) points.push(a.map((v, k) => (v + (b[k] - v) * i / n) * half));
  };
  for (const dx of [-0.05, 0, 0.05]) line([dx, 0.05, -0.5], [dx, 0.07, 0.46], 40);
  for (const s of [-1, 1]) {
    line([0, 0.03, 0.42], [s * 0.12, 0.12, 0.62], 14);
    line([s * 0.12, 0.12, 0.62], [s * 0.24, 0.16, 0.80], 14);
  }
  return points;
})();

function bouquetPath(seconds) {
  const phase = TAU * seconds / LOOP, early = Math.max(0, -seconds / INTRO);
  const orbit = phase - TAU * TURNS * early ** 1.6;
  const height = 2.15 + 0.28 * Math.sin(2 * phase + 0.6) + 0.10 * Math.sin(5 * phase);
  return [2.30 * Math.sin(orbit) - 5.0 * early ** 7, height - 6.6 * early ** 1.4,
    (1.9 + 0.5 * early) * Math.cos(orbit)];
}

function drawButterfly(where, before, after, seconds) {
  const beat = Math.sin(FLAPS * TAU * seconds / LOOP), flap = (24 + 40 * beat) * Math.PI / 180;
  const c = Math.cos(flap), s = Math.sin(flap);
  const ahead = unit([after[0] - before[0], (after[1] - before[1]) * 0.6, after[2] - before[2]]);
  const side = unit(cross([-0.15, 1.0, 0.75], ahead)), up = cross(ahead, side);
  const cw = CELL_W * view.fit, ch = CELL_H * view.fit, cells = new Map();

  const put = (x, y, z, color, light) => {
    const p = toView([0, 1, 2].map(k => where[k] + x * side[k] + y * up[k] + z * ahead[k] + (k === 1 ? -0.05 * beat : 0)));
    const k = view.focal / (CAMERA - p[2]);
    const col = Math.floor((view.w / 2 + k * p[0]) / cw), row = Math.floor((view.h / 2 - k * (p[1] + CENTER)) / ch);
    const id = row * 10000 + col, old = cells.get(id);
    if (!old || p[2] > old.depth) cells.set(id, { col, row, depth: p[2], color, light });
  };
  const lightOf = sign => {
    let n = toView([0, 1, 2].map(k => -sign * s * side[k] + c * up[k]));
    if (n[2] < 0) n = n.map(v => -v);
    const diffuse = Math.max((n[0] * KEY[0] + n[1] * KEY[1] + n[2] * KEY[2] + 0.35) / 1.35, 0);
    return (0.66 + 0.44 * diffuse) * 1.22;
  };
  const right = lightOf(1), left = lightOf(-1);
  for (const p of wing) {
    put(p.x * c, p.x * s, p.z, p.color, right);
    put(-p.x * c, p.x * s, p.z, p.color, left);
  }
  for (const p of body) put(p[0], p[1], p[2], [92, 70, 62], 1.1);

  const ink = "morpho{}fly()";
  ctx.font = `bold ${ch}px Menlo, Consolas, monospace`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";
  for (const cell of cells.values()) {
    const color = cell.color.map(v => Math.min(255, v * cell.light)), x = cell.col * cw, y = cell.row * ch;
    ctx.fillStyle = css(color.map(v => v * 0.66));
    ctx.fillRect(x, y, cw + 0.3, ch + 0.3);
    ctx.fillStyle = css(color);
    ctx.fillText(ink[(cell.col + 5 * cell.row) % ink.length] || "/", x + cw / 2, y + ch / 2);
  }
}

/* ---------- the words ---------- */

function layoutLines() {
  const lines = (tall.matches ? script.tall : script.wide).map(text => ({ text }));
  const probe = settledCtx, name = lines[lines.length - 1];
  const font = size => `${size}px "Fleur De Leah", cursive`;
  const box = line => {
    probe.font = font(line.size);
    const m = probe.measureText(line.text);
    Object.assign(line, {
      left: m.actualBoundingBoxLeft, width: m.actualBoundingBoxLeft + m.actualBoundingBoxRight,
      up: m.actualBoundingBoxAscent, height: m.actualBoundingBoxAscent + m.actualBoundingBoxDescent,
    });
  };
  for (const line of lines) { line.size = 100; box(line); }
  const widest = Math.max(...lines.slice(0, -1).map(l => l.width));
  const small = 100 * Math.min(view.w * (tall.matches ? 0.80 : 0.60), view.h * 1.25) / widest;
  for (const line of lines) { line.size = line === name ? small * (tall.matches ? 1.75 : 1.9) : small; box(line); }

  const gap = (tall.matches ? 0.06 : 0.03) * small;
  let total = lines.reduce((sum, l) => sum + l.height, gap * (lines.length - 1));
  const squeeze = Math.min(1, view.h * 0.74 / total, view.w * 0.84 / name.width);
  for (const line of lines) { line.size *= squeeze; box(line); }
  total = lines.reduce((sum, l) => sum + l.height, gap * squeeze * (lines.length - 1));
  let y = (view.h - total) / 2;
  for (const line of lines) {
    line.x = (view.w - line.width) / 2;
    line.y = y;
    line.font = font(line.size);
    y += line.height + gap * squeeze;
  }
  return lines;
}

// Turns each line of handwriting into little coloured cells, like the bouquet is.
function buildWords() {
  const lines = layoutLines(), cells = [];
  const pw = Math.max(2, Math.round(CELL_W * view.fit * view.dpr * 0.55));
  const ph = Math.max(3, Math.round(CELL_H * view.fit * view.dpr * 0.55));
  const sheet = document.createElement("canvas"), sc = sheet.getContext("2d", { willReadFrequently: true });
  lines.forEach((line, index) => {
    const x0 = Math.floor(line.x * view.dpr / pw) * pw - pw, y0 = Math.floor(line.y * view.dpr / ph) * ph - ph;
    const cols = Math.ceil(line.width * view.dpr / pw) + 3, rows = Math.ceil(line.height * view.dpr / ph) + 3;
    sheet.width = cols * pw; sheet.height = rows * ph;
    sc.scale(view.dpr, view.dpr);
    sc.font = line.font;
    sc.fillText(line.text, line.x + line.left - x0 / view.dpr, line.y + line.up - y0 / view.dpr);
    const data = sc.getImageData(0, 0, sheet.width, sheet.height).data;
    const isName = index === lines.length - 1;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      let ink = 0;
      for (let y = r * ph; y < (r + 1) * ph; y++) for (let x = c * pw; x < (c + 1) * pw; x++) ink += data[(y * sheet.width + x) * 4 + 3];
      ink /= 255 * pw * ph;
      if (ink < 0.12) continue;
      const down = r / rows, along = c / cols;
      let color = isName
        ? mix(mix(WHITE, PINK, smooth(0.15, 0.75, down)), DEEP, 0.45 * smooth(0.55, 1, down))
        : mix(WHITE, PINK, 0.12 + 0.30 * down);
      color = mix(color, WHITE, 0.20 * Math.random());
      color = color.map(v => v * (0.25 + 0.75 * Math.min(1, ink * 1.15)));
      cells.push({ x: (x0 + c * pw) / view.dpr, y: (y0 + r * ph) / view.dpr, along, line: index, color });
    }
  });
  words = { lines, cells, cw: pw / view.dpr, ch: ph / view.dpr };
}

/* ---------- choreography ---------- */

function planFlight() {
  const stops = [], unitX = view.w;
  const tallScreen = tall.matches;
  let t = 1.25;
  const first = words.lines[0];
  stops.push({ t: 0.15, x: -unitX * 0.25, y: first.y - first.height * 0.6 });
  words.lines.forEach((line, i) => {
    const seconds = i === words.lines.length - 1 ? 1.25 : (tallScreen ? 1.05 : 1.75);
    line.from = t;
    line.to = t + seconds;
    for (let k = 0; k <= 4; k++) {
      const u = k / 4;
      stops.push({ t: t + seconds * u, x: line.x + line.width * u, y: line.y + line.height * (0.36 + 0.10 * Math.sin(u * TAU)) });
    }
    t += seconds;
    const next = words.lines[i + 1];
    if (next) {       // swing back to the start of the next line
      stops.push({ t: t + 0.36, x: view.w / 2, y: (line.y + line.height * 0.5 + next.y + next.height * 0.45) / 2 });
      t += 0.80;
    }
  });
  const name = words.lines[words.lines.length - 1];
  flight = {
    stops, end: t, done: t + 0.9, dive: null,
    rest: { x: Math.min(name.x + name.width * 1.04, view.w * 0.87), y: name.y + name.height * 0.12, r: Math.min(view.w, view.h) * 0.055 },
  };
  for (const cell of words.cells) {
    const line = words.lines[cell.line];
    cell.born = line.from + (line.to - line.from) * cell.along + 0.05 + 0.22 * Math.random();
    cell.time = 0.55 + 0.35 * Math.random();
    const [x, y] = toScreen(wordPath(cell.born));
    const size = 0.022 * view.focal * 6.7 / CAMERA;
    cell.sx = x + gauss() * size; cell.sy = y + gauss() * size;
    cell.dx = gauss() * size * 3; cell.dy = size * (1 + 5 * Math.random());
    cell.state = 0;   // 0 waiting, 1 flying in, 2 settled, 3 flying out, 4 gone
  }
}

function wordPath(t) {
  const { stops, rest, end } = flight;
  const on = stops.findIndex(s => s.t > t), n = stops.length;
  let x, y;
  if (on === 0) ({ x, y } = stops[0]);
  else if (on < 0) ({ x, y } = stops[n - 1]);
  else {
    const a = stops[on - 1], b = stops[on], before = stops[on - 2] || a, after = stops[on + 1] || b;
    const slope = (p, q) => [(q.x - p.x) / (q.t - p.t), (q.y - p.y) / (q.t - p.t)];
    [x, y] = hermite([a.x, a.y], slope(before, b), [b.x, b.y], slope(a, after), b.t - a.t, (t - a.t) / (b.t - a.t));
  }
  const w = smooth(end - 0.5, end + 0.9, t), a = 1.7 * (t - end);
  x += (rest.x + rest.r * Math.sin(a) - x) * w;
  y += (rest.y - rest.r * 0.6 * Math.sin(2 * a) - y) * w;
  return toWorld(x, y);
}

// Where the sun sits in the willow video, and the spot far behind it that she flies to.
const SUN = { phone: [0.695, 0.585], desktop: [0.585, 0.540] };
function sunAt() {
  const shape = SHAPES[shapeName()], [x, y] = SUN[shapeName()];
  return [view.w / 2 + (x - 0.5) * shape.w * view.fit, view.h / 2 + (y - 0.5) * shape.h * view.fit];
}
function beyondSun() {
  const [sx, sy] = sunAt(), depth = -130, k = view.focal / (CAMERA - depth), c = Math.cos(TILT), s = Math.sin(TILT);
  const y = (view.h / 2 - sy) / k - CENTER;
  return [(sx - view.w / 2) / k, y * c + depth * s, depth * c - y * s];
}

const DIVE = 1.7;
function butterflyAt(t) {
  if (t < leaveAt) return wordPath(t);
  if (film.name !== "lilies") {
    if (!flight.dive) flight.dive = { p0: wordPath(leaveAt), p1: beyondSun() };
    const u = clamp((t - leaveAt) / DIVE, 0, 1.1), e = 1 - (1 - Math.min(u, 1)) ** 1.5, { p0, p1 } = flight.dive;
    const a = wordPath(t), stay = 1 - smooth(0, 0.5, u);       // she keeps fluttering as she turns away
    return p0.map((v, i) => v + (a[i] - v) * stay + (p1[i] - v) * e * (u * 0.5 + 0.5) + (u > 1 ? u - 1 : 0));
  }
  if (t >= leaveAt + DIVE) return bouquetPath(-INTRO + t - leaveAt - DIVE);
  if (!flight.dive) {
    const e = 0.03, v = (p, q) => p.map((x, k) => (q[k] - x) / e);
    flight.dive = {
      p0: wordPath(leaveAt), v0: v(wordPath(leaveAt - e), wordPath(leaveAt)),
      p1: bouquetPath(-INTRO), v1: v(bouquetPath(-INTRO), bouquetPath(-INTRO + e)).map(x => x * 0.6),
    };
  }
  const { p0, v0, p1, v1 } = flight.dive;
  return hermite(p0, v0, p1, v1, DIVE, (t - leaveAt) / DIVE);
}

// The words come loose and drift to where the next picture is about to begin.
function letGo() {
  leaveAt = clock;
  videoAt = clock + DIVE;
  for (const v of [bloom, loop]) { v.pause(); if (v.currentTime > 0) v.currentTime = 0; }   // Safari can let them run on
  const sun = film.name === "willow" && sunAt(), glow = Math.min(view.w, view.h) * 0.09;
  for (const cell of words.cells) {
    const y = -5.1 + 2.6 * Math.random() ** 1.4, r = interp(y, [-5.15, -4.42, -4.1, -2.1], [0.95, 0.42, 0.36, 1.34]) * Math.sqrt(Math.random());
    const a = TAU * Math.random();
    [cell.tx, cell.ty] = sun ? [sun[0] + gauss() * glow, sun[1] + gauss() * glow] : toScreen([r * Math.sin(a), y, r * Math.cos(a)]);
    cell.out = clock + 0.15 + 0.75 * (1 - cell.x / view.w) + 0.45 * Math.random();
    cell.fall = 1.25 + 0.5 * Math.random();
    cell.dx = gauss() * view.focal * 0.035; cell.dy = -Math.random() * view.focal * 0.03;
  }
}

/* ---------- drawing ---------- */

function bake(cell) {
  settledCtx.fillStyle = css(cell.color);
  settledCtx.fillRect(Math.round(cell.x * view.dpr), Math.round(cell.y * view.dpr), Math.round(words.cw * view.dpr), Math.round(words.ch * view.dpr));
}
function unbake(cell) {
  settledCtx.clearRect(Math.round(cell.x * view.dpr), Math.round(cell.y * view.dpr), Math.round(words.cw * view.dpr), Math.round(words.ch * view.dpr));
}

function drawWords(t) {
  const leaving = t >= leaveAt;
  for (const cell of words.cells) {
    if (cell.state === 0 && t >= cell.born) cell.state = 1;
    if (cell.state === 1 && t >= cell.born + cell.time) { cell.state = 2; bake(cell); }
    if (cell.state === 2 && leaving && t >= cell.out) { cell.state = 3; unbake(cell); }
    if (cell.state === 3 && t >= cell.out + cell.fall) cell.state = 4;
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, sky.width, sky.height);
  ctx.drawImage(settled, 0, 0);
  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);

  const grain = Math.max(1, 2.6 * view.fit);
  for (const cell of words.cells) {
    if (cell.state === 1) {
      const p = (t - cell.born) / cell.time, e = smooth(0, 1, p), lift = Math.sin(Math.PI * p);
      ctx.fillStyle = css(mix(cell.color, DUST, 0.85 * (1 - p) ** 1.5));
      ctx.fillRect(cell.sx + (cell.x - cell.sx) * e + cell.dx * lift, cell.sy + (cell.y - cell.sy) * e + cell.dy * lift, grain, grain);
    } else if (cell.state === 2) {
      const age = t - cell.born - cell.time;
      if (age < 0.5) {
        ctx.fillStyle = css(FRESH, 0.7 * Math.exp(-age / 0.14));
        ctx.fillRect(cell.x, cell.y, words.cw, words.ch);
      }
    } else if (cell.state === 3) {
      const p = (t - cell.out) / cell.fall, e = p * p * (3 - 2 * p), lift = Math.sin(Math.PI * p);
      const color = p < 0.5 ? mix(cell.color, DUST, p * 1.2) : mix(DUST, film.name === "willow" ? SUNLIGHT : PAPER, smooth(0.5, 0.95, p));
      ctx.fillStyle = css(color, 1 - smooth(0.88, 1, p));
      ctx.fillRect(cell.x + (cell.tx - cell.x) * e + cell.dx * lift, cell.y + (cell.ty - cell.y) * e + cell.dy * lift, grain, grain);
    }
  }
  if (t > flight.end && !leaving) twinkle(t);
}

// Dew on the letters while they rest.
function twinkle(t) {
  for (let i = 0; i < 14; i++) {
    const beat = t * 0.8 + i * 0.377, turn = Math.floor(beat), p = beat - turn;
    const cell = words.cells[Math.floor(Math.abs(Math.sin(turn * 127.1 + i * 311.7)) * 43758.5453) % words.cells.length];
    if (!cell || cell.state !== 2) continue;
    const a = Math.sin(Math.PI * p) ** 3, r = words.ch * (0.6 + 1.6 * a), x = cell.x + words.cw / 2, y = cell.y + words.ch / 2;
    ctx.fillStyle = css([255, 255, 255], a);
    ctx.fillRect(x - r, y - 0.5, r * 2, 1);
    ctx.fillRect(x - 0.5, y - r, 1, r * 2);
  }
}

function tick(now) {
  clock += Math.min((now - last) / 1000, 0.05);
  last = now;
  const ready = blocked || film.primed || clock > flight.done + 90;
  if (leaveAt === Infinity && !asking && clock > flight.done + HOLD_SECONDS && ready) {
    if (blocked) { asking = true; offer(say.blocked, unblock); }
    else letGo();
  }
  drawWords(clock);
  if (!videoShown && (film.name === "lilies" || clock < leaveAt + DIVE)) {
    const t = clock, e = 0.04, handover = leaveAt + DIVE + INTRO;
    // once she leaves the words, her wings beat in time with the video
    if (t > 0.15) drawButterfly(butterflyAt(t), butterflyAt(t - e), butterflyAt(t + e), t < leaveAt ? t : t - handover);
  }
  if (clock >= videoAt && act === "words") startBloom();
  if (videoShown && words.cells.every(c => c.state === 4)) {
    wipe();
    return;
  }
  frame = requestAnimationFrame(tick);
}

/* ---------- the films ---------- */

// Each scene has two videos: "bloom" builds it once, "loop" carries on forever.
function makeFilm(name) {
  const shape = shapeName(), box = document.createElement("div");
  const add = (tag, attributes) => {
    const el = box.appendChild(document.createElement(tag));
    for (const [k, v] of Object.entries(attributes)) el.setAttribute(k, v);
    return el;
  };
  box.className = "film";
  const image = add("img", { alt: "" });
  const video = { muted: "", playsinline: "", preload: "auto", tabindex: "-1" };
  const carryOn = add("video", { ...video, loop: "" }), build = add("video", video);
  carryOn.muted = build.muted = true;
  sky.before(box);
  const made = { name, shape, box, still: image, loop: carryOn, bloom: build, stop: new AbortController() };
  if (calm.matches) {                // a still picture only: nothing to download
    made.hasBloom = made.hasLoop = Promise.resolve();
    return made;
  }
  // Each video is downloaded whole before it plays, so a slow connection makes her wait a
  // little longer at the words instead of watching the flowers stop halfway. The build-up first.
  const fetchInto = (el, url) => fetch(url, { signal: made.stop.signal })
    .then(r => { if (!r.ok) throw new Error(r.status); return r.blob(); })
    .then(blob => { el.src = URL.createObjectURL(blob); })
    .catch(err => { if (!made.stop.signal.aborted) el.src = url; });     // stream it, then
  made.hasBloom = fetchInto(build, `media/${name}-${shape}-bloom.mp4`);
  made.hasLoop = made.hasBloom.then(() => fetchInto(carryOn, `media/${name}-${shape}-loop.mp4`));
  return made;
}

// Once a film's build-up is here: can this phone play it without a tap?
function prepare(mine) {
  mine.hasBloom.then(async () => {
    if (film !== mine || mine.stop.signal.aborted) return;
    const allowed = await prime(mine.bloom);
    if (film !== mine) return;
    if (!allowed) blocked = true;
    mine.primed = true;
  });
  mine.hasLoop.then(() => { if (!mine.stop.signal.aborted && film === mine) prime(mine.loop); });
}

function dropFilm(old) {
  old.stop.abort();
  for (const v of [old.bloom, old.loop]) {
    v.onended = null;
    v.pause();
    if (v.src.startsWith("blob:")) URL.revokeObjectURL(v.src);
    v.removeAttribute("src");
    v.load();
  }
  old.box.remove();
}

// The next scene loads quietly while she is still in this one.
function getReady(name) {
  if (upcoming && upcoming.name === name && upcoming.shape === shapeName()) return;
  if (upcoming) dropFilm(upcoming);
  upcoming = makeFilm(name);
}

function useFilm(name) {
  getReady(name);
  const old = film;
  film = upcoming; upcoming = null;
  ({ bloom, loop } = film);
  if (old) { old.box.classList.add("gone"); setTimeout(dropFilm, 1200, old); }
}

function firstFrame(video, then) {
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(then);
  else video.addEventListener("timeupdate", then, { once: true });
}

// Starting and pausing straight away makes phones load the video early,
// and tells us whether the phone will let it play by itself.
async function prime(video) {
  try {
    await video.play();
    video.pause();
    video.currentTime = 0;
    return true;
  } catch (err) {
    return err.name !== "NotAllowedError";
  }
}

async function startBloom() {
  act = "bloom";
  const mine = film;
  firstFrame(bloom, () => {
    if (act !== "bloom" || film !== mine) return;
    videoShown = true;
    bloom.classList.add("shown");
  });
  bloom.onended = startLoop;
  try { await bloom.play(); } catch { if (film === mine && act === "bloom") showStill(); }
}

async function startLoop() {
  const mine = film;
  act = "loop";
  videoShown = true;
  loop.classList.add("shown");
  firstFrame(loop, () => mine.bloom.classList.remove("shown"));
  // the last frame of the build-up stays until the loop is here and playing
  mine.hasLoop.then(() => { if (film === mine) loop.play().catch(() => {}); });
  arrived();
}

function showStill() {
  act = "loop";
  videoShown = true;
  cancelAnimationFrame(frame);
  wipe();
  film.still.src = `media/${film.name}-${film.shape}-poster.jpg`;
  requestAnimationFrame(() => film.still.classList.add("shown"));
  arrived();
}

function arrived() {
  const next = then;
  then = null;
  if (next) next();
}

function wipe() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, sky.width, sky.height);
}

async function unblock() {       // runs inside her tap, so both videos are allowed to play
  await Promise.all([prime(bloom), prime(loop)]);
  letGo();
}

/* ---------- playing a scene ---------- */

function setStage() {
  measureView();
  buildWords();
  planFlight();
}

// The butterfly writes the lines, then they dissolve into the scene. "next" runs once it is there.
async function write(lines, name, next) {
  cancelAnimationFrame(frame);
  tidy();
  useFilm(name);
  script = lines; then = next;
  act = "words"; videoShown = blocked = asking = false;
  leaveAt = videoAt = Infinity; clock = 0;
  setStage();
  if (calm.matches) {             // for people whose device asks for less motion
    words.cells.forEach(bake);
    ctx.drawImage(settled, 0, 0);
    setTimeout(showStill, 4000);
    return;
  }
  last = performance.now();
  frame = requestAnimationFrame(tick);
  prepare(film);
}

// Straight into a scene, with nothing written first.
function play(name, next) {
  tidy();
  useFilm(name);
  then = next;
  videoShown = false;
  wipe();
  if (calm.matches) return showStill();
  const mine = film;
  mine.hasBloom.then(() => { if (film === mine) startBloom(); });
}

/* ---------- petals, fireflies and sparkle ---------- */

const DUSTS = {
  lilies: { colors: [PINK, WHITE, DUST, PAPER], fall: 60, petal: [WHITE, PINK] },
  willow: { colors: [[255, 226, 178], [255, 214, 140], [206, 222, 96]], fall: -34, petal: [[206, 222, 96], [78, 136, 44]] },
  ring: { colors: [[255, 255, 255], [214, 226, 255]], fall: 30, petal: null },
};
let sparks = [], sparkFrame = 0, sparkTime = 0, drift = null, driftClock = 0;

function wake() {
  if (!sparkFrame) { sparkTime = performance.now(); sparkFrame = requestAnimationFrame(drawSparks); }
}

// A little puff of whatever the scene is made of.
function burst(x, y) {
  if (calm.matches || act !== "loop") return;
  const look = DUSTS[film.name], reach = Math.min(view.w, view.h) * 0.16;
  for (let i = 0; i < 36; i++) {
    const a = TAU * Math.random(), v = reach * (0.3 + 1.5 * Math.random() ** 2);
    sparks.push({
      x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v - reach * 0.4, fall: look.fall * (0.5 + Math.random()),
      age: 0, life: 1 + 1.6 * Math.random(), size: 1.4 + 1.6 * Math.random(), beat: TAU * Math.random(),
      color: look.colors[i % look.colors.length],
    });
  }
  wake();
}

// Things that float about by themselves while she watches.
function floatAbout(name) {
  drift = calm.matches ? null : name;
  driftClock = 0;
  if (drift) wake();
}

function spawn(dt) {
  const every = { lilies: 0.9, willow: 0.45, ring: 0.12 }[drift];
  for (driftClock += dt; driftClock > every; driftClock -= every) {
    const beat = TAU * Math.random();
    if (drift === "lilies") {           // petals falling from above
      sparks.push({ x: view.w * Math.random(), y: -24, vx: gauss() * 10, vy: 24, fall: 46, age: 0, life: view.h / 30 + 3,
        size: 9 + 6 * Math.random(), beat, turn: gauss() * 1.2, petal: DUSTS.lilies.petal });
    } else if (drift === "willow") {    // fireflies
      sparks.push({ x: view.w * Math.random(), y: view.h * (0.2 + 0.6 * Math.random()), vx: gauss() * 12, vy: -4 - 10 * Math.random(),
        fall: 0, age: 0, life: 4 + 4 * Math.random(), size: 2.4, beat, firefly: true });
    } else {                            // sparkle around the ring
      sparks.push({ x: view.w * (0.5 + 0.22 * gauss()), y: view.h * (0.42 + 0.18 * gauss()), vx: 0, vy: 0, fall: 0, age: 0,
        life: 0.8 + 0.8 * Math.random(), size: 2 + 5 * Math.random(), beat, star: true });
    }
  }
}

function drawSparks(now) {
  const dt = Math.min((now - sparkTime) / 1000, 0.05);
  sparkTime = now;
  if (act !== "loop") { sparks = []; sparkFrame = 0; return; }
  wipe();
  if (drift) spawn(dt);
  sparks = sparks.filter(s => s.age < s.life && s.y < view.h + 40);
  if (!sparks.length && !drift) { sparkFrame = 0; return; }
  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
  const drag = Math.exp(-2.2 * dt);
  for (const s of sparks) {
    s.age += dt;
    s.vx *= drag;
    s.vy = s.vy * drag + s.fall * dt * 1.6;
    s.x += (s.vx + 16 * Math.sin(s.beat + 1.6 * s.age)) * dt;
    s.y += s.vy * dt;
    const left = 1 - s.age / s.life, glow = Math.sin(Math.PI * s.age / s.life);
    if (s.petal) drawPetal(s, Math.min(1, left * 3, s.age * 2));
    else if (s.firefly) {
      ctx.fillStyle = css([255, 226, 178], 0.18 * glow * glow);
      ctx.fillRect(s.x - 4, s.y - 4, 10.4, 10.4);
      ctx.fillStyle = css([255, 236, 190], glow * glow);
      ctx.fillRect(s.x, s.y, s.size, s.size);
    } else if (s.star) {
      const r = s.size * glow ** 2;
      ctx.fillStyle = css([255, 255, 255], glow ** 3);
      ctx.fillRect(s.x - r, s.y - 0.5, r * 2, 1);
      ctx.fillRect(s.x - 0.5, s.y - r, 1, r * 2);
    } else {
      ctx.fillStyle = css(s.color, left ** 0.7 * (0.75 + 0.25 * Math.sin(s.beat + 12 * s.age)));
      ctx.fillRect(s.x, s.y, s.size, s.size);
    }
  }
  sparkFrame = requestAnimationFrame(drawSparks);
}

// A petal made of small cells, like everything else here.
function drawPetal(s, alpha) {
  const a = s.beat + s.turn * s.age, c = Math.cos(a), n = Math.sin(a), lean = Math.cos(s.beat + 2.2 * s.age), step = 2.6;
  for (let v = -1; v <= 1; v += step / s.size) {
    const half = 0.46 * Math.sqrt(1 - v * v) * (1 - 0.35 * v);
    for (let u = -half; u <= half; u += step / s.size) {
      const x = u * s.size * (0.3 + 0.7 * Math.abs(lean)), y = v * s.size;
      ctx.fillStyle = css(mix(s.petal[0], s.petal[1], smooth(-0.9, 1, v + Math.abs(u))), alpha);
      ctx.fillRect(s.x + x * c - y * n, s.y + x * n + y * c, step, step);
    }
  }
}

/* ---------- words on top of the scenes ---------- */

const note = $("note"), letter = $("letter"), ending = $("ending");
const say = STORY.buttons;
const SPEED = +new URLSearchParams(location.search).get("fast") || 1;     // ?fast=8 runs it quicker, for checking
const STOP = Symbol("a newer run took over");
let run = 0, paper = null;

function wait(seconds) { return new Promise(done => setTimeout(done, seconds * 1000 / SPEED)); }

function offer(label, action) {
  button.textContent = label;
  button.hidden = false;
  button.onclick = e => { button.hidden = true; action(e); };
}

function tidy() {
  button.hidden = ending.hidden = true;
  note.replaceChildren();
  closeLetter();
}

function line(parent, className, text) {
  const p = parent.appendChild(document.createElement("p"));
  p.className = className;
  p.textContent = text;
  return p;
}

// One kind thing at a time, fading in and out.
async function affirm(list, step, linger = 0) {
  for (const [i, text] of list.entries()) {
    const p = line(note, "kind", text);
    note.replaceChildren(p);
    if (!linger) later(0.5, () => burst(view.w * (0.3 + 0.4 * Math.random()), view.h * (i % 2 ? 0.3 : 0.68)));
    await step(wait(2.6 + text.length * 0.05 + linger));
    p.classList.add("leaving");
    await step(wait(1.3));
  }
  note.replaceChildren();
}

function later(seconds, action) { setTimeout(action, seconds * 1000 / SPEED); }

// A letter that scrolls itself, slowly enough to read. She can still scroll it by hand.
function readLetter({ title, dear, text, sign }) {
  closeLetter();
  return new Promise(done => {
    const sheet = document.createElement("article");
    line(sheet, "title", title);
    if (dear) line(sheet, "dear", dear);
    text.forEach(t => line(sheet, "", t));
    if (sign) line(sheet, "sign", sign);
    letter.replaceChildren(sheet);
    letter.className = "";
    letter.hidden = false;
    const words = text.join(" ").split(/\s+/).length;
    const room = () => Math.max(0, sheet.offsetHeight - letter.clientHeight * 0.62);
    const seconds = words / 3.3;                            // a gentle reading pace
    let y = 0, last = performance.now(), restUntil = last + 3500 / SPEED, finished = false;
    paper = { frame: 0, push: dy => { y = clamp(y + dy, 0, room()); restUntil = performance.now() + 3000; } };
    const roll = now => {
      const dt = Math.min(now - last, 50) / 1000;
      last = now;
      if (now > restUntil) y = Math.min(room(), y + room() / seconds * dt * SPEED);
      sheet.style.transform = `translate3d(0, ${-y.toFixed(1)}px, 0)`;
      if (y >= room() && !finished) {
        finished = true;
        later(5, () => { letter.classList.add("leaving"); later(1.5, () => { closeLetter(); done(); }); });
      }
      if (paper) paper.frame = requestAnimationFrame(roll);
    };
    paper.frame = requestAnimationFrame(roll);
  });
}

function closeLetter() {
  if (paper) cancelAnimationFrame(paper.frame);
  paper = null;
  letter.hidden = true;
}

letter.addEventListener("wheel", e => { e.preventDefault(); paper?.push(e.deltaY); }, { passive: false });
let fingerY = null;
letter.addEventListener("touchstart", e => { fingerY = e.touches[0].clientY; }, { passive: true });
letter.addEventListener("touchmove", e => {
  const y = e.touches[0].clientY;
  if (fingerY !== null) paper?.push(fingerY - y);
  fingerY = y;
}, { passive: true });

function showCounter() {
  ending.replaceChildren();
  const today = new Intl.DateTimeFormat("en-CA", { timeZone: "Asia/Karachi", year: "numeric", month: "2-digit", day: "2-digit" }).format(new Date());
  const daysSince = date => Math.round((Date.parse(today) - Date.parse(date)) / 864e5);
  const months = (today.slice(0, 4) - STORY.together.slice(0, 4)) * 12 + (today.slice(5, 7) - STORY.together.slice(5, 7));
  const isTheDay = months > 0 && today.slice(8) === STORY.together.slice(8);
  const years = months / 12, count = months % 12 ? `${months} month${months > 1 ? "s" : ""}` : `${years} year${years > 1 ? "s" : ""}`;
  line(ending, "days", `${daysSince(STORY.together)} days of us`);
  line(ending, "since", isTheDay ? `${count} today. i remembered.` : `and ${daysSince(STORY.texted)} since you texted first`);
  ending.hidden = false;
}

/* ---------- the story, start to end, all by itself ---------- */

const scene = (lines, name) => new Promise(done => write(lines, name, done));
const ringScene = () => new Promise(done => play("ring", done));
const shade = look => { film.box.classList.remove("dim", "dimmer"); if (look) film.box.classList.add(look); };

async function story() {
  const mine = ++run;
  const step = async promise => { const value = await promise; if (mine !== run) throw STOP; return value; };
  try {
    await step(scene(STORY.opening, "lilies"));
    getReady("willow");
    floatAbout("lilies");
    await step(wait(3));
    shade("dim");
    await step(affirm(STORY.forHer, step));
    shade();
    await step(wait(2));

    await step(scene(STORY.dream, "willow"));
    getReady("ring");
    floatAbout("willow");
    await step(wait(3));
    shade("dim");
    await step(affirm(STORY.forUs, step));
    shade("dimmer");
    await step(readLetter(STORY.letters.zir));
    shade();
    await step(wait(1));

    await step(ringScene());
    getReady("lilies");
    floatAbout("ring");
    await step(wait(1));
    note.className = "low";
    await step(affirm([STORY.ring], step, 4));
    note.className = "";
    shade("dimmer");
    await step(readLetter(STORY.letters.us));

    await step(scene(STORY.finale, "lilies"));
    floatAbout("lilies");
    await step(wait(1.4));
    showCounter();
    await step(wait(12));
    offer(say.again, story);
  } catch (err) {
    if (err !== STOP) throw err;
  }
}

/* ---------- her song ---------- */

const song = $("song"), music = $("music"), disc = $("disc"), tune = $("tune");
let singing = false, wanted = true;

function startSong() {
  if (singing || !wanted) return;
  tune.volume = 0.9;
  tune.play().catch(() => {});        // before her first touch the browser says no, and that's fine
}

tune.addEventListener("playing", () => {
  singing = true;
  music.classList.add("on");
  song.hidden = true;
  disc.setAttribute("aria-label", "pause our song");
});
tune.addEventListener("pause", () => {
  singing = false;
  music.classList.remove("on");
  disc.setAttribute("aria-label", "play our song");
});

// Browsers only allow sound after the first touch, so the first touch anywhere starts it.
for (const type of ["pointerup", "touchend", "keydown"]) addEventListener(type, startSong, { capture: true, passive: true });
song.onclick = startSong;
disc.onclick = () => {                 // the little record pauses and plays it
  wanted = !singing;
  wanted ? tune.play().catch(() => {}) : tune.pause();
};

startSong();
setTimeout(() => {                     // a gentle hint, which goes away by itself
  if (singing) return;
  song.textContent = say.song;
  song.hidden = false;
  setTimeout(() => song.classList.add("fading"), 16000);
  setTimeout(() => { song.hidden = true; }, 17600);
}, 2500);

/* ---------- turning or resizing the screen ---------- */

addEventListener("resize", () => {
  if (act !== "words") return measureView();
  if (leaveAt !== Infinity) return;
  const t = clock;
  setStage();
  clock = t;                      // words already written are put straight back
  if (calm.matches) { words.cells.forEach(bake); ctx.drawImage(settled, 0, 0); }
});

tall.addEventListener("change", () => {
  if (upcoming) getReady(upcoming.name);
  if (!film || film.box.classList.contains("gone")) return;
  const old = film, look = old.box.className;
  film = makeFilm(old.name);
  film.box.className = look;
  ({ bloom, loop } = film);
  const wasStill = old.still.classList.contains("shown");
  dropFilm(old);
  if (act === "words") { if (!calm.matches) prepare(film); }
  else if (wasStill || calm.matches) showStill();
  else startLoop();
});

Promise.all(["Zir", "3000"].map(text => document.fonts.load('100px "Fleur De Leah"', text))).catch(() => {})
  .then(story);
