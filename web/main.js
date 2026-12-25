// Lip tracking in the browser. Same measurements as engine/vision.py and engine/segmenter.py:
// every number on screen comes from the camera frame. No frame leaves the page.
import { TESS, CONTOURS, OUTER, INNER } from "./mesh.js";

const $ = id => document.getElementById(id);
const video = $("video"), view = $("view"), lipsView = $("lips"), waveView = $("wave");
const g = view.getContext("2d"), lg = lipsView.getContext("2d"), wg = waveView.getContext("2d");
const LIPS = OUTER.concat(INNER);
const EYE_R = [33, 160, 158, 133, 153, 144], EYE_L = [362, 385, 387, 263, 373, 380];
const THRESHOLD = 0.009, WINDOW = 400;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

let mesh, stream, running = false, mode = "camera", shapes = [], lastMoved = -1e9, everMoved = false, ms = 0;
const wave = new Array(160).fill([0, 0]);
const light = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
light.canvas.width = light.canvas.height = 24;

const say = t => { $("status").textContent = t; };
const mean = (p, ids) => ids.reduce((a, i) => [a[0] + p[i][0] / ids.length, a[1] + p[i][1] / ids.length], [0, 0]);
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const deg = r => r * 180 / Math.PI;

async function load() {
  if (mesh) return;
  const m = new window.FaceMesh({ locateFile: f => new URL("vendor/" + f, location.href).href });
  m.setOptions({ maxNumFaces: 1, refineLandmarks: true, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  m.onResults(draw);
  await m.initialize();
  mesh = m;
}

async function start() {
  const b = $("start");
  b.disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw { name: "Unsupported" };
    say("Waiting for camera permission.");
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } } });
    video.srcObject = stream;
    await video.play();
    say("Loading the face tracker, about 10 MB the first time.");
    await load();
    running = true;
    $("intro").hidden = true;
    $("hud").hidden = false;
    loop();
  } catch (e) {
    stop();
    say(e.name === "NotAllowedError" ? "Camera access was refused. Allow it from the address bar, then try again."
      : e.name === "NotFoundError" ? "No camera was found on this device."
      : e.name === "NotReadableError" ? "Another app is using the camera. Close it and try again."
      : e.name === "Unsupported" ? "This browser cannot use the camera here. Try a current version of Safari, Chrome or Firefox."
      : "The face tracker could not start. Reload the page and try again.");
    if (!e.name || !/^Not|Unsupported/.test(e.name)) console.error(e);
  }
  b.disabled = false;
}

function stop() {
  running = false;
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  shapes = []; wave.fill([0, 0]);
  g.clearRect(0, 0, view.width, view.height);
  $("hud").hidden = true;
  $("intro").hidden = false;
  say("Video stays on this device. The microphone is never used.");
}

async function loop() {
  let last = -1;
  while (running) {
    if (video.readyState >= 2 && video.currentTime !== last) {
      last = video.currentTime;
      const t0 = performance.now();
      try { await mesh.send({ image: video }); }
      catch (e) { console.error(e); stop(); say("Tracking stopped. Reload the page and try again."); return; }
      ms = ms ? ms * 0.9 + (performance.now() - t0) * 0.1 : performance.now() - t0;
    }
    await new Promise(requestAnimationFrame);
  }
}

function measure(p, now) {
  const r = mean(p, EYE_R), l = mean(p, EYE_L), iod = dist(r, l);
  const c = (l[0] - r[0]) / iod, s = (l[1] - r[1]) / iod, mid = mean(p, LIPS);
  const shape = LIPS.map(i => {
    const x = p[i][0] - mid[0], y = p[i][1] - mid[1];
    return [(x * c + y * s) / iod, (-x * s + y * c) / iod];
  });
  shapes.push({ now, shape });
  shapes = shapes.filter(q => now - q.now <= WINDOW);
  let sum = 0;
  if (shapes.length > 2) for (let i = 0; i < LIPS.length; i++) {
    const mx = shapes.reduce((a, q) => a + q.shape[i][0], 0) / shapes.length;
    const my = shapes.reduce((a, q) => a + q.shape[i][1], 0) / shapes.length;
    for (const q of shapes) sum += (q.shape[i][0] - mx) ** 2 + (q.shape[i][1] - my) ** 2;
  }
  const motion = shapes.length > 2 ? Math.sqrt(sum / (shapes.length * LIPS.length)) : 0;
  const open = (dist(p[13], p[14]) + dist(p[82], p[87]) + dist(p[312], p[317])) / 3 / dist(p[61], p[291]);
  const d = (a, b) => [p[b][0] - p[a][0], p[b][1] - p[a][1], p[b][2] - p[a][2]];
  const across = d(33, 263), down = d(10, 152);
  return { iod, motion, open, yaw: deg(Math.atan2(across[2], Math.hypot(across[0], across[1]))),
    pitch: deg(Math.atan2(down[2], Math.hypot(down[0], down[1]))), roll: deg(Math.atan2(across[1], across[0])) };
}

function lighting(img, p) {
  const xs = p.map(q => q[0]), ys = p.map(q => q[1]);
  const x = Math.min(...xs), y = Math.min(...ys);
  light.drawImage(img, x, y, Math.max(...xs) - x, Math.max(...ys) - y, 0, 0, 24, 24);
  const d = light.getImageData(0, 0, 24, 24).data, v = [];
  for (let i = 0; i < d.length; i += 4) v.push(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
  const m = v.reduce((a, b) => a + b) / v.length, sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length);
  return (1 - Math.min(1, Math.abs(m - 128) / 105) ** 2) * (0.4 + 0.6 * Math.min(1, sd / 32));
}

function path(ctx, pts, close) {
  ctx.beginPath();
  pts.forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]));
  if (close) ctx.closePath();
}

function edges(list, p) {
  g.beginPath();
  for (let i = 0; i < list.length; i += 2) { g.moveTo(...p[list[i]]); g.lineTo(...p[list[i + 1]]); }
  g.stroke();
}

const FILTER = { camera: "saturate(.85) contrast(1.04)", mesh: "saturate(.2) brightness(.45)", mono: "grayscale(1) contrast(1.15)" };

function draw(res) {
  if (!running) return;
  const now = performance.now(), dpr = Math.min(2, devicePixelRatio || 1);
  const W = view.clientWidth, H = view.clientHeight;
  if (view.width !== Math.round(W * dpr) || view.height !== Math.round(H * dpr)) { view.width = Math.round(W * dpr); view.height = Math.round(H * dpr); }
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#030405"; g.fillRect(0, 0, W, H);
  const img = res.image, iw = video.videoWidth, ih = video.videoHeight, s = Math.max(W / iw, H / ih);
  const X = x => W / 2 - (x - iw / 2) * s, Y = y => H / 2 + (y - ih / 2) * s;
  if (mode !== "holo") {
    g.save(); g.translate(W, 0); g.scale(-1, 1); g.filter = FILTER[mode];
    g.drawImage(img, W / 2 - iw * s / 2, H / 2 - ih * s / 2, iw * s, ih * s); g.restore();
  }
  const lm = res.multiFaceLandmarks?.[0];
  if (!lm) {
    shapes = [];
    wave.shift(); wave.push([0, 0]);
    $("m-face").textContent = "Searching"; $("m-lips").textContent = "None"; $("m-light").textContent = "None"; $("m-head").textContent = "None";
    $("say").textContent = "Move your face into the frame.";
    lg.clearRect(0, 0, 192, 192);
    drawWave(); return;
  }
  const raw = lm.map(q => [q.x * iw, q.y * ih, q.z * iw]);
  const p = raw.map(q => [X(q[0]), Y(q[1])]);
  const m = measure(raw, now), level = Math.min(1, m.motion / 0.03);
  if (m.motion > THRESHOLD) { lastMoved = now; everMoved = true; }
  const moving = now - lastMoved < 600;

  const strong = mode === "mesh" ? 0.36 : mode === "holo" ? 0.3 : 0.1;
  g.lineWidth = 0.5; g.strokeStyle = `rgba(0,245,255,${strong})`; edges(TESS, p);
  g.lineWidth = 0.9; g.strokeStyle = `rgba(0,245,255,${strong * 1.8})`; edges(CONTOURS, p);
  g.fillStyle = `rgba(255,255,255,${mode === "camera" ? 0.35 : 0.6})`;
  for (const q of p) g.fillRect(q[0] - 0.8, q[1] - 0.8, 1.6, 1.6);

  // scan line
  const fy0 = Math.min(...p.map(q => q[1])), fy1 = Math.max(...p.map(q => q[1]));
  const fx0 = Math.min(...p.map(q => q[0])), fx1 = Math.max(...p.map(q => q[0]));
  if (!still) {
    const y = fy0 + (fy1 - fy0) * (0.5 - 0.5 * Math.cos(now / 900));
    g.strokeStyle = "rgba(0,245,255,.4)"; g.lineWidth = 0.8; path(g, [[fx0 - 14, y], [fx1 + 14, y]]); g.stroke();
  }
  // particles pushed out by real lip movement
  const c = mean(p, OUTER);
  if (level > 0.12 && !still) OUTER.forEach((i, k) => {
    for (let n = 0; n < 2; n++) {
      const f = (now / 1100 + k * 0.37 + n * 0.5) % 1, r = f * 0.7 * level;
      g.fillStyle = `rgba(0,245,255,${(1 - f) * 0.8 * level})`;
      g.fillRect(p[i][0] + (p[i][0] - c[0]) * r - 1, p[i][1] + (p[i][1] - c[1]) * r * 1.6 - 1, 2, 2);
    }
  });
  // lips
  const outer = OUTER.map(i => p[i]), inner = INNER.map(i => p[i]);
  g.save(); g.shadowColor = "#00f5ff"; g.shadowBlur = 8 + 18 * level; g.strokeStyle = "#00f5ff"; g.lineWidth = 1.8;
  path(g, outer, true); g.stroke(); g.restore();
  g.fillStyle = `rgba(0,245,255,${0.05 + 0.1 * level})`; path(g, outer, true); g.fill();
  g.strokeStyle = "rgba(0,245,255,.8)"; g.lineWidth = 1; path(g, inner, true); g.stroke();
  // mouth box
  const bx = Math.min(...outer.map(q => q[0])) - 16, by = Math.min(...outer.map(q => q[1])) - 14;
  const bw = Math.max(...outer.map(q => q[0])) + 16 - bx, bh = Math.max(...outer.map(q => q[1])) + 14 - by, t = 9;
  g.strokeStyle = "#00f5ff"; g.lineWidth = 1.3; g.beginPath();
  for (const [x, y, dx, dy] of [[bx, by, t, t], [bx + bw, by, -t, t], [bx, by + bh, t, -t], [bx + bw, by + bh, -t, -t]]) {
    g.moveTo(x + dx, y); g.lineTo(x, y); g.lineTo(x, y + dy);
  }
  g.stroke();

  // magnified lips
  const mc = mean(raw, OUTER), side = m.iod * 1.75;
  lg.save(); lg.translate(192, 0); lg.scale(-1, 1); lg.filter = "grayscale(1) contrast(1.1)";
  lg.drawImage(img, mc[0] - side / 2, mc[1] - side / 2, side, side, 0, 0, 192, 192); lg.restore();

  wave.shift(); wave.push([m.motion, m.open]); drawWave();
  const lum = lighting(img, raw), f = x => (x < 0 ? "-" : "+") + Math.abs(x).toFixed(0);
  $("m-face").textContent = "Locked"; $("m-lips").textContent = moving ? "Moving" : "Still";
  $("m-move").textContent = m.motion.toFixed(3); $("m-open").textContent = m.open.toFixed(2);
  $("m-light").textContent = lum > 0.7 ? "Good" : lum > 0.35 ? "Fair" : "Poor";
  $("m-head").textContent = `Y${f(m.yaw)} P${f(m.pitch)} R${f(m.roll)}`; $("m-ms").textContent = ms.toFixed(0) + " ms";
  $("say").textContent = m.iod / iw < 0.045 ? "Move a little closer."
    : moving ? "Your lips are moving. The Mac app would be reading this."
    : everMoved ? "Lips still. The Mac app would finish the sentence here."
    : "Mouth something. The wave below is your lips, not sound.";
}

function drawWave() {
  const dpr = Math.min(2, devicePixelRatio || 1), W = waveView.clientWidth, H = 56;
  if (waveView.width !== Math.round(W * dpr)) { waveView.width = Math.round(W * dpr); waveView.height = H * dpr; }
  wg.setTransform(dpr, 0, 0, dpr, 0, 0); wg.clearRect(0, 0, W, H);
  const step = W / wave.length;
  wave.forEach(([motion, open], i) => {
    const h = Math.max(0.5, Math.min(1, motion / 0.035) * 26), x = i * step;
    wg.fillStyle = `rgba(0,245,255,${0.12 + 0.8 * i / wave.length})`;
    wg.fillRect(x, 28 - h, Math.max(1, step * 0.4), 2 * h);
  });
}

$("start").onclick = start;
$("stop").onclick = stop;
document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {
  mode = b.dataset.mode;
  document.querySelectorAll("[data-mode]").forEach(x => x.setAttribute("aria-pressed", x === b));
});
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("cmd").textContent); $("copy").textContent = "Copied"; }
  catch { getSelection().selectAllChildren($("cmd")); $("copy").textContent = "Selected. Press ⌘C"; }
  setTimeout(() => { $("copy").textContent = "Copy"; }, 2500);
};
