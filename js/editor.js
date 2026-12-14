import {
  MIN_POINTS,
  METRICS,
  WARPS,
  applyDeform,
  applyHyperbolic,
  describeStatus,
  diskToImage,
  gradientDistance2,
  imageToDisk,
  makeGrid,
  prepareEuclidean,
  prepareHyperbolic,
} from "./mls.mjs";

const S = 800;
const WARP_CARDS = {
  affine: {
    title: "Stretch",
    line: "Squash, lean, and shift. Needs 3 pins, not in a line.",
    paths: ["M7 13 L23 8 L25 21 L9 24 Z"],
  },
  similarity: {
    title: "Turn and resize",
    line: "The photo keeps its proportions. Needs 2 pins.",
    paths: [
      "M9 12 h12 v12 H9 Z",
      "M15 12 V8",
      "M11 8 a4 4 0 0 1 8 0",
      "M18 21 L23 26",
      "M20.2 26 H23.5 V22.7",
    ],
    fills: ["M19 8 L21.6 5.8 L21.6 10.2 Z"],
  },
  rigid: {
    title: "Turn",
    line: "Size stays the same. Needs 1 pin.",
    paths: ["M22 16 a8 8 0 1 1 -2.3 -5.7"],
    fills: ["M22.6 13.1 L18.3 11.4 L20.9 8.2 Z"],
  },
};
const METRIC_LABEL = {
  euclidean: "Smooth, from each pin",
  polar: "Around the center",
  gradient: "Stay inside edges",
  hyperbolic: "Stronger toward the rim",
};
const METRIC_HELP = {
  euclidean: "A pin tugs hardest up close, then fades. This is the usual look.",
  polar: "Distance is measured as radius and angle around the middle of the photo.",
  gradient: "The bend prefers to stay inside a region instead of crossing a strong edge.",
  hyperbolic: "A small drag near the rim covers more of the photo than the same drag in the middle.",
};

const view = document.querySelector("#view");
const overlay = document.querySelector("#overlay");
const screen = view.getContext("2d", { willReadFrequently: true });
const pen = overlay.getContext("2d");
const meshCanvas = document.createElement("canvas");
const gl = meshCanvas.getContext("webgl", { premultipliedAlpha: false, alpha: false });
const mesh2d = gl ? null : meshCanvas.getContext("2d");

const state = {
  image: null,
  pixels: null,
  width: 0,
  height: 0,
  stem: "warp",
  p: [],
  q: [],
  warp: "affine",
  metric: "euclidean",
  alpha: 1,
  lambdaT: 0,
  ripple: false,
  K: 2.5,
  step: 12,
  placing: true,
  original: false,
  selected: null,
  error: null,
};

const ui = {
  file: document.querySelector("#file"),
  fileLabel: document.querySelector("#file-label"),
  warps: document.querySelector("#warps"),
  warpHelp: document.querySelector("#warp-help"),
  metric: document.querySelector("#metric"),
  metricHelp: document.querySelector("#metric-help"),
  alpha: document.querySelector("#alpha"),
  alphaValue: document.querySelector("#alpha-value"),
  lambdaField: document.querySelector("#lambda-field"),
  lambda: document.querySelector("#lambda"),
  lambdaValue: document.querySelector("#lambda-value"),
  lambdaNote: document.querySelector("#lambda-note"),
  diskField: document.querySelector("#disk-field"),
  disk: document.querySelector("#disk"),
  diskValue: document.querySelector("#disk-value"),
  ripple: document.querySelector("#ripple"),
  placing: document.querySelector("#placing"),
  original: document.querySelector("#original"),
  step: document.querySelector("#step"),
  stepValue: document.querySelector("#step-value"),
  rest: document.querySelector("#rest"),
  clear: document.querySelector("#clear"),
  handles: document.querySelector("#handles"),
  pinSection: document.querySelector("#pin-section"),
  bake: document.querySelector("#bake"),
  save: document.querySelector("#save"),
  status: document.querySelector("#status"),
  coach: document.querySelector("#coach"),
  coachTitle: document.querySelector("#coach-title"),
  coachBody: document.querySelector("#coach-body"),
};

let model = null;
let modelKey = "";
let grid = null;
let grad = null;
let gradKey = "";

const gpu = gl ? createRenderer(gl) : null;

function createRenderer(gl) {
  const vert = compile(gl, gl.VERTEX_SHADER, `
    attribute vec2 aPos;
    attribute vec2 aUv;
    uniform vec2 uSize;
    varying vec2 vUv;
    void main() {
      vec2 clip = vec2(aPos.x / uSize.x * 2.0 - 1.0, 1.0 - aPos.y / uSize.y * 2.0);
      gl_Position = vec4(clip, 0.0, 1.0);
      vUv = aUv;
    }
  `);
  const frag = compile(gl, gl.FRAGMENT_SHADER, `
    precision mediump float;
    varying vec2 vUv;
    uniform sampler2D uTex;
    void main() {
      gl_FragColor = texture2D(uTex, vUv);
    }
  `);
  const program = gl.createProgram();
  gl.attachShader(program, vert);
  gl.attachShader(program, frag);
  gl.linkProgram(program);
  gl.useProgram(program);
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const pos = gl.createBuffer();
  const uv = gl.createBuffer();
  const idx = gl.createBuffer();
  return {
    program,
    tex,
    pos,
    uv,
    idx,
    locPos: gl.getAttribLocation(program, "aPos"),
    locUv: gl.getAttribLocation(program, "aUv"),
    locSize: gl.getUniformLocation(program, "uSize"),
    indexCount: 0,
  };
}

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  return shader;
}

function setTexture(image) {
  if (!gpu) return;
  gl.bindTexture(gl.TEXTURE_2D, gpu.tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
}

function drawMesh(width, height, positions, uvs, indices) {
  if (!gpu) return drawMesh2d(width, height, positions, uvs, indices);
  meshCanvas.width = width;
  meshCanvas.height = height;
  gl.viewport(0, 0, width, height);
  gl.clearColor(0, 0, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.useProgram(gpu.program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gpu.pos);
  gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(gpu.locPos);
  gl.vertexAttribPointer(gpu.locPos, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, gpu.uv);
  gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(gpu.locUv);
  gl.vertexAttribPointer(gpu.locUv, 2, gl.FLOAT, false, 0, 0);
  gl.uniform2f(gpu.locSize, width, height);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gpu.idx);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.DYNAMIC_DRAW);
  gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_SHORT, 0);
}

function drawMesh2d(width, height, positions, uvs, indices) {
  if (!mesh2d || !state.image) return;
  meshCanvas.width = width;
  meshCanvas.height = height;
  mesh2d.setTransform(1, 0, 0, 1, 0, 0);
  mesh2d.fillStyle = "#000";
  mesh2d.fillRect(0, 0, width, height);
  const w = state.width;
  const h = state.height;
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t];
    const b = indices[t + 1];
    const c = indices[t + 2];
    paintTriangle(
      mesh2d, state.image,
      [uvs[a * 2] * w, (1 - uvs[a * 2 + 1]) * h],
      [uvs[b * 2] * w, (1 - uvs[b * 2 + 1]) * h],
      [uvs[c * 2] * w, (1 - uvs[c * 2 + 1]) * h],
      [positions[a * 2], positions[a * 2 + 1]],
      [positions[b * 2], positions[b * 2 + 1]],
      [positions[c * 2], positions[c * 2 + 1]],
    );
  }
}

function paintTriangle(ctx, image, s0, s1, s2, d0, d1, d2) {
  const denom = s0[0] * (s1[1] - s2[1]) + s1[0] * (s2[1] - s0[1]) + s2[0] * (s0[1] - s1[1]);
  if (Math.abs(denom) < 1e-6) return;
  const m11 = (d0[0] * (s1[1] - s2[1]) + d1[0] * (s2[1] - s0[1]) + d2[0] * (s0[1] - s1[1])) / denom;
  const m12 = (d0[0] * (s2[0] - s1[0]) + d1[0] * (s0[0] - s2[0]) + d2[0] * (s1[0] - s0[0])) / denom;
  const m21 = (d0[1] * (s1[1] - s2[1]) + d1[1] * (s2[1] - s0[1]) + d2[1] * (s0[1] - s1[1])) / denom;
  const m22 = (d0[1] * (s2[0] - s1[0]) + d1[1] * (s0[0] - s2[0]) + d2[1] * (s1[0] - s0[0])) / denom;
  const dx = (d0[0] * (s1[0] * s2[1] - s2[0] * s1[1]) + d1[0] * (s2[0] * s0[1] - s0[0] * s2[1]) + d2[0] * (s0[0] * s1[1] - s1[0] * s0[1])) / denom;
  const dy = (d0[1] * (s1[0] * s2[1] - s2[0] * s1[1]) + d1[1] * (s2[0] * s0[1] - s0[0] * s2[1]) + d2[1] * (s0[0] * s1[1] - s1[0] * s0[1])) / denom;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(d0[0], d0[1]);
  ctx.lineTo(d1[0], d1[1]);
  ctx.lineTo(d2[0], d2[1]);
  ctx.closePath();
  ctx.clip();
  ctx.setTransform(m11, m21, m12, m22, dx, dy);
  ctx.drawImage(image, 0, 0);
  ctx.restore();
}

function flatPoints(list) {
  const out = new Float64Array(list.length * 2);
  list.forEach((p, i) => {
    out[i * 2] = p[0];
    out[i * 2 + 1] = p[1];
  });
  return out;
}

function geometry() {
  const w = state.width;
  const h = state.height;
  return {
    cx: (w - 1) / 2,
    cy: (h - 1) / 2,
    half: Math.hypot((w - 1) / 2, (h - 1) / 2),
  };
}

function lambdaValue() {
  const { half } = geometry();
  return ((1 - state.lambdaT) * 0.05 + state.lambdaT * 5) * half;
}

function previewView(canvas) {
  const margin = 48;
  const scale = (canvas - 2 * margin) / Math.max(state.width, state.height);
  return {
    canvas,
    scale,
    ox: (canvas - scale * state.width) / 2,
    oy: (canvas - scale * state.height) / 2,
    diskCenter: (canvas - 1) / 2,
    diskRadius: canvas / 2 - 10,
  };
}

function toScreen(x, y, frame) {
  if (state.metric === "hyperbolic" && !state.original) {
    const g = geometry();
    const z = imageToDisk(x, y, g.cx, g.cy, state.K, g.half);
    return [z[0] * frame.diskRadius + frame.diskCenter, z[1] * frame.diskRadius + frame.diskCenter];
  }
  return [x * frame.scale + frame.ox, y * frame.scale + frame.oy];
}

function fromScreen(sx, sy, frame) {
  if (state.metric === "hyperbolic" && !state.original) {
    const g = geometry();
    let zx = (sx - frame.diskCenter) / frame.diskRadius;
    let zy = (sy - frame.diskCenter) / frame.diskRadius;
    const r = Math.hypot(zx, zy);
    if (r > 0.995) {
      zx *= 0.995 / r;
      zy *= 0.995 / r;
    }
    return diskToImage(zx, zy, g.cx, g.cy, state.K, g.half);
  }
  return [(sx - frame.ox) / frame.scale, (sy - frame.oy) / frame.scale];
}

function indicesFor(nx, ny) {
  const data = new Uint16Array((nx - 1) * (ny - 1) * 6);
  let k = 0;
  for (let r = 0; r < ny - 1; r++) {
    for (let c = 0; c < nx - 1; c++) {
      const i = r * nx + c;
      data[k++] = i;
      data[k++] = i + 1;
      data[k++] = i + nx;
      data[k++] = i + 1;
      data[k++] = i + nx + 1;
      data[k++] = i + nx;
    }
  }
  return data;
}

function uvsFor(grid) {
  const uv = new Float32Array(grid.xy.length);
  for (let i = 0; i < grid.xy.length; i += 2) {
    uv[i] = grid.xy[i] / state.width;
    uv[i + 1] = 1 - grid.xy[i + 1] / state.height;
  }
  return uv;
}

function project(imageXY, frame) {
  const out = new Float32Array(imageXY.length);
  if (state.metric === "hyperbolic") {
    const g = geometry();
    for (let i = 0; i < imageXY.length; i += 2) {
      const z = imageToDisk(imageXY[i], imageXY[i + 1], g.cx, g.cy, state.K, g.half);
      out[i] = z[0] * frame.diskRadius + frame.diskCenter;
      out[i + 1] = z[1] * frame.diskRadius + frame.diskCenter;
    }
    return out;
  }
  for (let i = 0; i < imageXY.length; i += 2) {
    out[i] = imageXY[i] * frame.scale + frame.ox;
    out[i + 1] = imageXY[i + 1] * frame.scale + frame.oy;
  }
  return out;
}

function rebuildModel() {
  if (!state.image) return;
  grid = makeGrid(state.width, state.height, state.step);
  const count = state.p.length;
  state.error = null;
  model = null;
  if (count < MIN_POINTS[state.warp]) return;
  const g = geometry();
  const opt = {
    alpha: state.alpha,
    ripple: state.ripple,
    lambda: lambdaValue(),
    cx: g.cx,
    cy: g.cy,
    half: g.half,
    K: state.K,
  };
  if (state.metric === "gradient") {
    const key = `${state.step}:${state.p.map((p) => p.map((n) => n.toFixed(2)).join(",")).join(";")}`;
    if (key !== gradKey) {
      grad = gradientDistance2(state.pixels, state.width, state.height, grid, flatPoints(state.p));
      gradKey = key;
    }
    opt.grad = grad;
  }
  const points = flatPoints(state.p);
  const fit = state.metric === "hyperbolic"
    ? prepareHyperbolic(grid, points, state.warp, opt)
    : prepareEuclidean(grid, points, state.warp, state.metric, opt);
  if (fit.error) {
    state.error = fit.error;
    return;
  }
  model = fit;
}

function deformedImageSpace() {
  if (!model) return grid.xy;
  const targets = flatPoints(state.q);
  if (state.metric === "hyperbolic") return applyHyperbolic(model, targets, { ...geometry(), K: state.K });
  return applyDeform(model, targets);
}

function paint(frame, withHandles, handleList) {
  if (!state.image) return;
  if (!grid) rebuildModel();
  const positions = project(state.original || !model ? grid.xy : deformedImageSpace(), frame);
  const uvs = uvsFor(grid);
  const indices = indicesFor(grid.nx, grid.ny);
  view.width = frame.canvas;
  view.height = frame.canvas;
  screen.setTransform(1, 0, 0, 1, 0, 0);
  if (state.original) {
    screen.fillStyle = "#000";
    screen.fillRect(0, 0, frame.canvas, frame.canvas);
    screen.drawImage(state.image, frame.ox, frame.oy, state.width * frame.scale, state.height * frame.scale);
  } else {
    drawMesh(frame.canvas, frame.canvas, positions, uvs, indices);
    screen.drawImage(meshCanvas, 0, 0);
  }
  if (!withHandles) return;
  overlay.width = frame.canvas;
  overlay.height = frame.canvas;
  pen.clearRect(0, 0, frame.canvas, frame.canvas);
  if (state.metric === "hyperbolic" && !state.original) {
    pen.strokeStyle = "#5a5a5a";
    pen.lineWidth = 1;
    pen.beginPath();
    pen.arc(frame.diskCenter, frame.diskCenter, frame.diskRadius, 0, Math.PI * 2);
    pen.stroke();
  }
  if (!state.original) {
    state.p.forEach((rest, i) => {
      const moved = state.q[i];
      if (Math.hypot(rest[0] - moved[0], rest[1] - moved[1]) < 2) return;
      const [x0, y0] = toScreen(rest[0], rest[1], frame);
      const [x1, y1] = toScreen(moved[0], moved[1], frame);
      pen.strokeStyle = "rgba(244, 239, 230, 0.72)";
      pen.lineWidth = 1.5;
      pen.setLineDash([3, 4]);
      pen.beginPath();
      pen.moveTo(x0, y0);
      pen.lineTo(x1, y1);
      pen.stroke();
      pen.setLineDash([]);
      pen.beginPath();
      pen.arc(x0, y0, 5, 0, Math.PI * 2);
      pen.stroke();
    });
  }
  pen.font = "700 12px 'Avenir Next', 'Segoe UI', sans-serif";
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  handleList.forEach((point, i) => {
    const [x, y] = toScreen(point[0], point[1], frame);
    pen.beginPath();
    pen.fillStyle = i === state.selected ? "#e7a15a" : "#f4efe6";
    pen.strokeStyle = "#1c140c";
    pen.lineWidth = 2;
    pen.arc(x, y, i === state.selected ? 13 : 11, 0, Math.PI * 2);
    pen.fill();
    pen.stroke();
    pen.fillStyle = "#1c140c";
    pen.fillText(String(i + 1), x, y + 0.5);
  });
}

function render() {
  if (!state.image) return;
  const key = [
    state.warp, state.metric, state.alpha, state.lambdaT, state.ripple, state.K, state.step,
    state.p.map((p) => p.join(",")).join(";"),
  ].join("|");
  if (key !== modelKey) {
    rebuildModel();
    modelKey = key;
  }
  const frame = previewView(S);
  paint(frame, true, state.original ? state.p : state.q);
  const status = describeStatus({
    warp: state.warp,
    count: state.p.length,
    placing: state.placing,
    error: state.error,
  });
  ui.status.textContent = status;
  const ready = !state.error && state.p.length >= MIN_POINTS[state.warp];
  ui.save.disabled = !ready;
  ui.bake.disabled = !ready;
  ui.save.title = ready ? "Download the bent photo" : status;
  ui.warpHelp.textContent = state.error ? status : "";
  syncCoach(ready);
  ui.lambdaField.hidden = state.metric !== "polar";
  ui.lambdaNote.hidden = state.metric !== "polar";
  ui.diskField.hidden = state.metric !== "hyperbolic";
  ui.pinSection.hidden = state.p.length === 0;
  syncHandles();
}

function syncCoach(ready) {
  if (state.error) {
    ui.coach.hidden = false;
    ui.coachTitle.textContent = "Move a pin off the line";
    ui.coachBody.textContent = "Stretch needs the pins to form a triangle.";
    return;
  }
  const need = MIN_POINTS[state.warp] - state.p.length;
  if (need > 0) {
    ui.coach.hidden = false;
    ui.coachTitle.textContent = state.p.length ? (need === 1 ? "One more pin" : `${need} more pins`) : "Click the photo";
    ui.coachBody.textContent = WARP_CARDS[state.warp].line;
    return;
  }
  ui.coach.hidden = ready;
}

function syncHandles() {
  ui.handles.replaceChildren();
  if (!state.p.length) {
    const item = document.createElement("li");
    item.textContent = "No handles yet.";
    item.style.color = "var(--muted)";
    ui.handles.append(item);
    return;
  }
  state.p.forEach((_, i) => {
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = state.selected === i ? `Pin ${i + 1} · dragging` : `Pin ${i + 1}`;
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Remove";
    button.addEventListener("click", () => removeHandle(i));
    item.append(label, button);
    ui.handles.append(item);
  });
}

function removeHandle(index) {
  const i = index == null ? (state.selected == null ? state.p.length - 1 : state.selected) : index;
  if (i < 0 || i >= state.p.length) return;
  state.p.splice(i, 1);
  state.q.splice(i, 1);
  state.selected = null;
  modelKey = "";
  render();
}

function pointerPos(event) {
  const rect = overlay.getBoundingClientRect();
  return [
    ((event.clientX - rect.left) / rect.width) * S,
    ((event.clientY - rect.top) / rect.height) * S,
  ];
}

function nearestHandle(sx, sy) {
  const frame = previewView(S);
  const list = state.original ? state.p : state.q;
  let best = -1;
  let bestD = 22;
  list.forEach((point, i) => {
    const [x, y] = toScreen(point[0], point[1], frame);
    const d = Math.hypot(x - sx, y - sy);
    if (d <= bestD) {
      best = i;
      bestD = d;
    }
  });
  return best;
}

overlay.addEventListener("pointerdown", (event) => {
  if (!state.image) return;
  overlay.setPointerCapture(event.pointerId);
  const [x, y] = pointerPos(event);
  const hit = nearestHandle(x, y);
  if (hit >= 0) {
    state.selected = hit;
    render();
    return;
  }
  if (!state.placing || state.original) return;
  const frame = previewView(S);
  const point = fromScreen(x, y, frame);
  state.p.push(point);
  state.q.push(point.slice());
  modelKey = "";
  render();
});

overlay.addEventListener("pointermove", (event) => {
  if (state.selected == null || state.original) return;
  const [x, y] = pointerPos(event);
  state.q[state.selected] = fromScreen(x, y, previewView(S));
  render();
});

overlay.addEventListener("pointerup", () => {
  if (state.selected == null) return;
  state.selected = null;
  render();
});

function exportFrame() {
  const canvas = Math.max(state.width, state.height) + 80;
  const frame = {
    canvas,
    scale: 1,
    ox: (canvas - state.width) / 2,
    oy: (canvas - state.height) / 2,
    diskCenter: (canvas - 1) / 2,
    diskRadius: canvas / 2 - 10,
  };
  paint(frame, false, []);
  return frame;
}

function canvasImage() {
  return view;
}

ui.bake.addEventListener("click", () => {
  if (!state.image || state.error || state.p.length < MIN_POINTS[state.warp]) return;
  const frame = exportFrame();
  const shot = canvasImage();
  const ctx = shot.getContext("2d");
  const data = ctx.getImageData(0, 0, shot.width, shot.height).data;
  let minX = shot.width, minY = shot.height, maxX = 0, maxY = 0;
  for (let y = 0; y < shot.height; y++) {
    for (let x = 0; x < shot.width; x++) {
      const o = (y * shot.width + x) * 4;
      if (data[o] || data[o + 1] || data[o + 2]) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX <= minX || maxY <= minY) return;
  const cropped = document.createElement("canvas");
  cropped.width = maxX - minX + 1;
  cropped.height = maxY - minY + 1;
  cropped.getContext("2d").drawImage(shot, minX, minY, cropped.width, cropped.height, 0, 0, cropped.width, cropped.height);
  const moved = state.q.map((point) => {
    const [sx, sy] = toScreen(point[0], point[1], frame);
    return [sx - minX, sy - minY];
  });
  const next = new Image();
  next.onload = () => loadImage(next, state.stem, moved);
  next.src = cropped.toDataURL("image/png");
});

ui.save.addEventListener("click", () => {
  if (!state.image || state.error || state.p.length < MIN_POINTS[state.warp]) return;
  exportFrame();
  const link = document.createElement("a");
  const name = `${state.stem}_${state.metric}_${state.warp}`.replace(/[^a-z0-9_-]+/gi, "");
  link.download = `${name || "warp"}.png`;
  link.href = canvasImage().toDataURL("image/png");
  link.click();
  render();
});

ui.rest.addEventListener("click", () => {
  state.q = state.p.map((point) => point.slice());
  state.selected = null;
  render();
});

ui.clear.addEventListener("click", () => {
  state.p = [];
  state.q = [];
  state.selected = null;
  modelKey = "";
  render();
});

ui.file.addEventListener("change", () => {
  const file = ui.file.files && ui.file.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.onload = () => {
    URL.revokeObjectURL(url);
    loadImage(image, file.name.replace(/\.[^.]+$/, "") || "warp");
  };
  image.src = url;
});

function svgMark(paths, fills = []) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 32 32");
  svg.setAttribute("aria-hidden", "true");
  paths.forEach((d) => {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.8");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    svg.append(path);
  });
  fills.forEach((d) => {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "currentColor");
    path.setAttribute("stroke", "none");
    svg.append(path);
  });
  return svg;
}


function bindChoices() {
  WARPS.forEach((name) => {
    const card = WARP_CARDS[name];
    const label = document.createElement("label");
    label.className = "mode";
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "warp";
    input.value = name;
    input.checked = name === state.warp;
    input.addEventListener("change", () => {
      state.warp = name;
      modelKey = "";
      render();
    });
    const title = document.createElement("span");
    title.className = "mode-title";
    title.textContent = card.title;
    const line = document.createElement("span");
    line.className = "mode-line";
    line.textContent = card.line;
    label.append(input, svgMark(card.paths, card.fills || []), title, line);
    ui.warps.append(label);
  });
  METRICS.forEach((name) => {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = METRIC_LABEL[name];
    ui.metric.append(option);
  });
  ui.metricHelp.textContent = METRIC_HELP[state.metric];
}

ui.metric.addEventListener("change", () => {
  state.metric = ui.metric.value;
  ui.metricHelp.textContent = METRIC_HELP[state.metric];
  modelKey = "";
  render();
});

function bindSlider(input, valueNode, assign, format) {
  const paintValue = () => {
    const value = Number(input.value);
    valueNode.textContent = format ? format(value) : value.toFixed(input.step.includes(".") ? 2 : 0);
  };
  input.addEventListener("input", () => {
    assign(Number(input.value));
    paintValue();
    modelKey = "";
    render();
  });
  paintValue();
}

function fadeWord(value) {
  if (value < 0.85) return "Wider";
  if (value > 1.2) return "Tighter";
  return "Natural";
}

function angleWord(value) {
  if (value < 0.34) return "Radius";
  if (value > 0.66) return "Angle";
  return "Both";
}

function edgeWord(value) {
  if (value < 1.5) return "Gentle";
  if (value > 4) return "Rim";
  return "Balanced";
}

function detailWord(value) {
  if (value <= 10) return "Fine";
  if (value >= 24) return "Coarse";
  return "Medium";
}

bindSlider(ui.alpha, ui.alphaValue, (value) => { state.alpha = value; }, fadeWord);
bindSlider(ui.lambda, ui.lambdaValue, (value) => { state.lambdaT = value; }, angleWord);
bindSlider(ui.disk, ui.diskValue, (value) => { state.K = value; }, edgeWord);
bindSlider(ui.step, ui.stepValue, (value) => { state.step = value; }, detailWord);

ui.ripple.addEventListener("change", () => {
  state.ripple = ui.ripple.checked;
  modelKey = "";
  render();
});
ui.placing.addEventListener("change", () => {
  state.placing = ui.placing.checked;
  render();
});
ui.original.addEventListener("change", () => {
  state.original = ui.original.checked;
  render();
});

window.addEventListener("keydown", (event) => {
  if (event.key !== "Backspace" && event.key !== "Delete") return;
  if (event.target && event.target.closest && event.target.closest("input, select, textarea")) return;
  event.preventDefault();
  removeHandle(null);
});

function loadImage(image, stem, handles) {
  const maxSide = 1100;
  const scale = Math.min(1, maxSide / Math.max(image.width, image.height));
  const width = Math.max(2, Math.round(image.width * scale));
  const height = Math.max(2, Math.round(image.height * scale));
  const buffer = document.createElement("canvas");
  buffer.width = width;
  buffer.height = height;
  const ctx = buffer.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0, width, height);
  state.image = buffer;
  state.pixels = ctx.getImageData(0, 0, width, height).data;
  state.width = width;
  state.height = height;
  state.stem = stem || "warp";
  state.p = handles ? handles.map((point) => point.slice()) : [];
  state.q = state.p.map((point) => point.slice());
  state.selected = null;
  modelKey = "";
  gradKey = "";
  const name = state.stem === "lean" ? "Sample photo" : state.stem;
  ui.fileLabel.textContent = `${name} · ${width} × ${height}`;
  setTexture(buffer);
  render();
  document.body.dataset.ready = "1";
}

bindChoices();

const sample = new Image();
sample.onload = () => loadImage(sample, "lean");
sample.onerror = () => {
  ui.status.textContent = "The sample photo did not load. Choose a photo to start.";
  ui.coachTitle.textContent = "Choose a photo";
  ui.coachBody.textContent = "Then click it to drop a pin.";
};
sample.src = "data/lean.JPG";
