// Browser port of the MLS warp used by python/mls.py.
// Positions are image pixels. The editor maps them onto the preview canvas.

export const WARPS = ["affine", "similarity", "rigid"];
export const METRICS = ["euclidean", "polar", "gradient", "hyperbolic"];
export const MIN_POINTS = { affine: 3, similarity: 2, rigid: 1 };
const EPS = 1e-8;
const RIPPLE_B = 0.8;
const RIPPLE_K = 0.3;

export function gridSize(width, height, step) {
  return {
    nx: Math.max(2, Math.floor(width / step)),
    ny: Math.max(2, Math.floor(height / step)),
  };
}

export function makeGrid(width, height, step) {
  const { nx, ny } = gridSize(width, height, step);
  const xy = new Float64Array(ny * nx * 2);
  for (let r = 0; r < ny; r++) {
    const y = ny === 1 ? 0 : (r * (height - 1)) / (ny - 1);
    for (let c = 0; c < nx; c++) {
      const x = nx === 1 ? 0 : (c * (width - 1)) / (nx - 1);
      const i = (r * nx + c) * 2;
      xy[i] = x;
      xy[i + 1] = y;
    }
  }
  return { nx, ny, xy };
}

function hypot(x, y) {
  return Math.hypot(x, y);
}

function dist2At(grid, points, metric, opt) {
  const n = points.length / 2;
  const verts = grid.xy.length / 2;
  const d2 = new Float64Array(verts * n);
  for (let v = 0; v < verts; v++) {
    const x = grid.xy[v * 2];
    const y = grid.xy[v * 2 + 1];
    for (let i = 0; i < n; i++) {
      const px = points[i * 2];
      const py = points[i * 2 + 1];
      let value;
      if (metric === "polar") {
        const dx = x - opt.cx;
        const dy = y - opt.cy;
        const dpx = px - opt.cx;
        const dpy = py - opt.cy;
        const dr = hypot(dx, dy) - hypot(dpx, dpy);
        let dt = Math.atan2(dy, dx) - Math.atan2(dpy, dpx);
        dt = Math.atan2(Math.sin(dt), Math.cos(dt));
        value = dr * dr + (opt.lambda * dt) * (opt.lambda * dt);
      } else if (metric === "gradient") {
        value = opt.grad[v * n + i];
      } else if (metric === "disk") {
        value = hypDist(x, y, px, py) ** 2;
      } else {
        const dx = x - px;
        const dy = y - py;
        value = dx * dx + dy * dy;
      }
      d2[v * n + i] = value;
    }
  }
  return d2;
}

function hypDist(zx, zy, wx, wy) {
  const nr = zx - wx;
  const ni = zy - wy;
  const dr = 1 - (wx * zx + wy * zy);
  const di = -(wx * zy - wy * zx);
  const denom = Math.max(1e-15, Math.hypot(dr, di));
  return 2 * Math.atanh(Math.min(0.999999, Math.hypot(nr, ni) / denom));
}

export function precomputeWeights(grid, points, metric, opt) {
  const n = points.length / 2;
  const verts = grid.xy.length / 2;
  const d2 = dist2At(grid, points, metric, opt);
  const w = new Float64Array(verts * n);
  const wn = new Float64Array(verts * n);
  const alpha = opt.alpha ?? 1;
  const kRipple = opt.rippleK ?? RIPPLE_K;
  for (let v = 0; v < verts; v++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const id = v * n + i;
      let weight = 1 / Math.pow(d2[id] + (opt.eps ?? EPS), alpha);
      if (opt.ripple) weight *= 1 + RIPPLE_B * Math.cos(kRipple * Math.sqrt(Math.max(d2[id], 0)));
      w[id] = weight;
      sum += weight;
    }
    const inv = sum === 0 ? 0 : 1 / sum;
    for (let i = 0; i < n; i++) wn[v * n + i] = w[v * n + i] * inv;
  }
  return { w, wn, n, verts };
}

function invert2(a, b, c, d) {
  const det = a * d - b * c;
  if (Math.abs(det) < 1e-10) return null;
  const s = 1 / det;
  return [d * s, -b * s, -c * s, a * s];
}

// A is scalar (affine) or 2x2 row-major (similarity, rigid), matching utils.py.
export function constantsFromCentered(phat, vhat, w, wn, mode) {
  const verts = vhat.length / 2;
  const n = phat.length / verts / 2;
  const vlen = new Float64Array(verts);
  for (let v = 0; v < verts; v++) {
    vlen[v] = hypot(vhat[v * 2], vhat[v * 2 + 1]);
  }
  if (mode === "affine") {
    const A = new Float64Array(verts * n);
    for (let v = 0; v < verts; v++) {
      let a = 0, b = 0, c = 0, d = 0;
      for (let i = 0; i < n; i++) {
        const wi = w[v * n + i];
        const x = phat[(v * n + i) * 2];
        const y = phat[(v * n + i) * 2 + 1];
        a += wi * x * x;
        b += wi * x * y;
        d += wi * y * y;
      }
      c = b;
      const inv = invert2(a, b, c, d);
      if (!inv) return { error: "line" };
      const vx = vhat[v * 2];
      const vy = vhat[v * 2 + 1];
      const lx = vx * inv[0] + vy * inv[2];
      const ly = vx * inv[1] + vy * inv[3];
      for (let i = 0; i < n; i++) {
        const x = phat[(v * n + i) * 2];
        const y = phat[(v * n + i) * 2 + 1];
        A[v * n + i] = w[v * n + i] * (lx * x + ly * y);
      }
    }
    return { A, vlen, kind: "scalar" };
  }

  const A = new Float64Array(verts * n * 4);
  for (let v = 0; v < verts; v++) {
    let mu = 0;
    if (mode === "similarity") {
      for (let i = 0; i < n; i++) {
        const x = phat[(v * n + i) * 2];
        const y = phat[(v * n + i) * 2 + 1];
        mu += w[v * n + i] * (x * x + y * y);
      }
      if (mu < 1e-12) return { error: "line" };
      mu = 1 / mu;
    }
    const vx = vhat[v * 2];
    const vy = vhat[v * 2 + 1];
    // vmat rows: (vx, vy), (vy, -vx). Code stores orth(x, y) = (y, -x).
    const v00 = vx, v01 = vy, v10 = vy, v11 = -vx;
    for (let i = 0; i < n; i++) {
      const x = phat[(v * n + i) * 2];
      const y = phat[(v * n + i) * 2 + 1];
      const p00 = x, p01 = y, p10 = y, p11 = -x;
      // A = scale * pmat @ vmat^T, with vmat^T = [[v00, v10], [v01, v11]]
      const scale = (mode === "similarity" ? mu : 1) * w[v * n + i];
      const o = (v * n + i) * 4;
      A[o] = scale * (p00 * v00 + p01 * v01);
      A[o + 1] = scale * (p00 * v10 + p01 * v11);
      A[o + 2] = scale * (p10 * v00 + p11 * v01);
      A[o + 3] = scale * (p10 * v10 + p11 * v11);
    }
  }
  return { A, vlen, kind: "matrix" };
}

function centroid(wn, pts, verts, n) {
  const out = new Float64Array(verts * 2);
  for (let v = 0; v < verts; v++) {
    let x = 0, y = 0;
    for (let i = 0; i < n; i++) {
      const weight = wn[v * n + i];
      x += weight * pts[i * 2];
      y += weight * pts[i * 2 + 1];
    }
    out[v * 2] = x;
    out[v * 2 + 1] = y;
  }
  return out;
}

export function prepareEuclidean(grid, points, mode, metric, opt) {
  const built = precomputeWeights(grid, points, metric, opt);
  const n = built.n;
  const verts = built.verts;
  const star = centroid(built.wn, points, verts, n);
  const phat = new Float64Array(verts * n * 2);
  const vhat = new Float64Array(verts * 2);
  for (let v = 0; v < verts; v++) {
    vhat[v * 2] = grid.xy[v * 2] - star[v * 2];
    vhat[v * 2 + 1] = grid.xy[v * 2 + 1] - star[v * 2 + 1];
    for (let i = 0; i < n; i++) {
      phat[(v * n + i) * 2] = points[i * 2] - star[v * 2];
      phat[(v * n + i) * 2 + 1] = points[i * 2 + 1] - star[v * 2 + 1];
    }
  }
  const fit = constantsFromCentered(phat, vhat, built.w, built.wn, mode);
  if (fit.error) return fit;
  return { ...fit, wn: built.wn, n, verts, rigid: mode === "rigid" };
}

export function applyDeform(model, targets) {
  const { A, wn, vlen, kind, n, verts } = model;
  const star = centroid(wn, targets, verts, n);
  const out = new Float64Array(verts * 2);
  for (let v = 0; v < verts; v++) {
    let x = 0, y = 0;
    if (kind === "scalar") {
      for (let i = 0; i < n; i++) {
        const s = A[v * n + i];
        x += s * (targets[i * 2] - star[v * 2]);
        y += s * (targets[i * 2 + 1] - star[v * 2 + 1]);
      }
    } else {
      for (let i = 0; i < n; i++) {
        const qx = targets[i * 2] - star[v * 2];
        const qy = targets[i * 2 + 1] - star[v * 2 + 1];
        const o = (v * n + i) * 4;
        x += qx * A[o] + qy * A[o + 2];
        y += qx * A[o + 1] + qy * A[o + 3];
      }
      if (model.rigid) {
        const len = Math.max(Math.hypot(x, y), 1e-12);
        const scale = vlen[v] / len;
        x *= scale;
        y *= scale;
      }
    }
    out[v * 2] = x + star[v * 2];
    out[v * 2 + 1] = y + star[v * 2 + 1];
  }
  return out;
}

export function imageToDisk(x, y, cx, cy, K, half) {
  const dx = x - cx;
  const dy = y - cy;
  const rho = K * hypot(dx, dy) / half;
  const mag = Math.tanh(rho / 2);
  const ang = Math.atan2(dy, dx);
  return [mag * Math.cos(ang), mag * Math.sin(ang)];
}

export function diskToImage(zx, zy, cx, cy, K, half) {
  const r = Math.hypot(zx, zy);
  const rho = 2 * Math.atanh(Math.min(r, 1 - 1e-12));
  const s = (r > 1e-15 ? rho / r : 2) * half / K;
  return [cx + zx * s, cy + zy * s];
}

function divComplex(ar, ai, br, bi) {
  const d = br * br + bi * bi;
  return [(ar * br + ai * bi) / d, (ai * br - ar * bi) / d];
}

function tau(ar, ai, zr, zi) {
  return divComplex(zr - ar, zi - ai, 1 - (ar * zr + ai * zi), -(ar * zi - ai * zr));
}

function tauInv(ar, ai, zr, zi) {
  return divComplex(zr + ar, zi + ai, 1 + (ar * zr + ai * zi), ar * zi - ai * zr);
}

function log0(zr, zi) {
  const r = Math.hypot(zr, zi);
  const s = r > 1e-15 ? (2 * Math.atanh(Math.min(r, 0.999999)) / r) : 2;
  return [zr * s, zi * s];
}

function exp0(vr, vi) {
  const r = Math.hypot(vr, vi);
  const s = r > 1e-15 ? (Math.tanh(r / 2) / r) : 0.5;
  return [vr * s, vi * s];
}

function toDiskArray(xy, cx, cy, K, half) {
  const out = new Float64Array(xy.length);
  for (let i = 0; i < xy.length; i += 2) {
    const z = imageToDisk(xy[i], xy[i + 1], cx, cy, K, half);
    out[i] = z[0];
    out[i + 1] = z[1];
  }
  return out;
}

function lorentzCentroid(wn, zpts, verts, n) {
  const out = new Float64Array(verts * 2);
  for (let v = 0; v < verts; v++) {
    let x0 = 0, x1 = 0, x2 = 0;
    for (let i = 0; i < n; i++) {
      const zr = zpts[i * 2];
      const zi = zpts[i * 2 + 1];
      const r2 = zr * zr + zi * zi;
      const denom = Math.max(1e-8, 1 - r2);
      const weight = wn[v * n + i];
      x0 += weight * (1 + r2) / denom;
      x1 += weight * (2 * zr) / denom;
      x2 += weight * (2 * zi) / denom;
    }
    const norm = Math.sqrt(Math.max(1e-12, x0 * x0 - x1 * x1 - x2 * x2));
    x0 /= norm; x1 /= norm; x2 /= norm;
    out[v * 2] = x1 / (1 + x0);
    out[v * 2 + 1] = x2 / (1 + x0);
  }
  return out;
}

export function prepareHyperbolic(grid, points, mode, opt) {
  const diskGrid = toDiskArray(grid.xy, opt.cx, opt.cy, opt.K, opt.half);
  const diskP = toDiskArray(points, opt.cx, opt.cy, opt.K, opt.half);
  const disk = { xy: diskGrid, nx: grid.nx, ny: grid.ny };
  const built = precomputeWeights(disk, diskP, "disk", { ...opt, eps: 1e-12, rippleK: 0.3 });
  const n = built.n;
  const verts = built.verts;
  const star = lorentzCentroid(built.wn, diskP, verts, n);
  const phat = new Float64Array(verts * n * 2);
  const vhat = new Float64Array(verts * 2);
  for (let v = 0; v < verts; v++) {
    const moved = log0(...tau(star[v * 2], star[v * 2 + 1], diskGrid[v * 2], diskGrid[v * 2 + 1]));
    vhat[v * 2] = moved[0];
    vhat[v * 2 + 1] = moved[1];
    for (let i = 0; i < n; i++) {
      const p = log0(...tau(star[v * 2], star[v * 2 + 1], diskP[i * 2], diskP[i * 2 + 1]));
      phat[(v * n + i) * 2] = p[0];
      phat[(v * n + i) * 2 + 1] = p[1];
    }
  }
  const fit = constantsFromCentered(phat, vhat, built.w, built.wn, mode);
  if (fit.error) return fit;
  return { ...fit, wn: built.wn, n, verts, hyperbolic: true, rigid: mode === "rigid" };
}

export function applyHyperbolic(model, targets, opt) {
  const diskQ = toDiskArray(targets, opt.cx, opt.cy, opt.K, opt.half);
  const { A, wn, vlen, kind, n, verts } = model;
  const star = lorentzCentroid(wn, diskQ, verts, n);
  const out = new Float64Array(verts * 2);
  for (let v = 0; v < verts; v++) {
    let x = 0, y = 0;
    const hats = [];
    for (let i = 0; i < n; i++) {
      hats.push(log0(...tau(star[v * 2], star[v * 2 + 1], diskQ[i * 2], diskQ[i * 2 + 1])));
    }
    if (kind === "scalar") {
      for (let i = 0; i < n; i++) {
        x += A[v * n + i] * hats[i][0];
        y += A[v * n + i] * hats[i][1];
      }
    } else {
      for (let i = 0; i < n; i++) {
        const o = (v * n + i) * 4;
        x += hats[i][0] * A[o] + hats[i][1] * A[o + 2];
        y += hats[i][0] * A[o + 1] + hats[i][1] * A[o + 3];
      }
      if (model.rigid) {
        const len = Math.max(Math.hypot(x, y), 1e-12);
        const scale = vlen[v] / len;
        x *= scale;
        y *= scale;
      }
    }
    const back = tauInv(star[v * 2], star[v * 2 + 1], ...exp0(x, y));
    const img = diskToImage(back[0], back[1], opt.cx, opt.cy, opt.K, opt.half);
    out[v * 2] = img[0];
    out[v * 2 + 1] = img[1];
  }
  return out;
}

// Squared geodesic distance on a coarse gradient-cost graph. Shape matches grid vertices × handles.
export function gradientDistance2(image, width, height, grid, points) {
  const step = Math.max(3, Math.ceil(Math.max(width, height) / 140));
  const gw = Math.max(2, Math.floor(width / step));
  const gh = Math.max(2, Math.floor(height / step));
  const cost = new Float32Array(gw * gh);
  const gray = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const o = i * 4;
    gray[i] = (0.299 * image[o] + 0.587 * image[o + 1] + 0.114 * image[o + 2]) / 255;
  }
  let peak = 1e-6;
  const mag = new Float32Array(width * height);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const gx = gray[y * width + x + 1] - gray[y * width + x - 1];
      const gy = gray[(y + 1) * width + x] - gray[(y - 1) * width + x];
      const m = Math.hypot(gx, gy);
      mag[y * width + x] = m;
      if (m > peak) peak = m;
    }
  }
  for (let r = 0; r < gh; r++) {
    for (let c = 0; c < gw; c++) {
      const x = Math.min(width - 1, c * step);
      const y = Math.min(height - 1, r * step);
      cost[r * gw + c] = 1 + 12 * Math.min(1, mag[y * width + x] / peak);
    }
  }
  const n = points.length / 2;
  const nodes = gw * gh;
  const dist = [];
  for (let i = 0; i < n; i++) dist.push(dijkstra(cost, gw, gh, points[i * 2] / step, points[i * 2 + 1] / step));
  const verts = grid.xy.length / 2;
  const out = new Float64Array(verts * n);
  for (let v = 0; v < verts; v++) {
    const fx = grid.xy[v * 2] / step;
    const fy = grid.xy[v * 2 + 1] / step;
    const x0 = Math.max(0, Math.min(gw - 2, Math.floor(fx)));
    const y0 = Math.max(0, Math.min(gh - 2, Math.floor(fy)));
    const tx = fx - x0;
    const ty = fy - y0;
    for (let i = 0; i < n; i++) {
      const d = dist[i];
      const a = d[y0 * gw + x0];
      const b = d[y0 * gw + x0 + 1];
      const c = d[(y0 + 1) * gw + x0];
      const e = d[(y0 + 1) * gw + x0 + 1];
      const value = a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + c * (1 - tx) * ty + e * tx * ty;
      out[v * n + i] = value * value;
    }
  }
  return out;
}

function dijkstra(cost, gw, gh, sx, sy) {
  const nodes = gw * gh;
  const dist = new Float32Array(nodes);
  dist.fill(1e12);
  const seen = new Uint8Array(nodes);
  const heap = new MinHeap();
  const x0 = Math.max(0, Math.min(gw - 1, Math.round(sx)));
  const y0 = Math.max(0, Math.min(gh - 1, Math.round(sy)));
  const start = y0 * gw + x0;
  dist[start] = 0;
  heap.push(0, start);
  const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  while (heap.size) {
    const [d, u] = heap.pop();
    if (seen[u]) continue;
    seen[u] = 1;
    const x = u % gw;
    const y = (u - x) / gw;
    for (const [dx, dy] of dirs) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
      const v = ny * gw + nx;
      const step = Math.hypot(dx, dy) * 0.5 * (cost[u] + cost[v]) * 3;
      const nd = d + step;
      if (nd < dist[v]) {
        dist[v] = nd;
        heap.push(nd, v);
      }
    }
  }
  return dist;
}

class MinHeap {
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  push(cost, node) {
    const a = this.a;
    a.push([cost, node]);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p][0] <= a[i][0]) break;
      const tmp = a[p]; a[p] = a[i]; a[i] = tmp;
      i = p;
    }
  }
  pop() {
    const a = this.a;
    const top = a[0];
    const last = a.pop();
    if (a.length && last) {
      a[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1;
        const r = l + 1;
        let s = i;
        if (l < a.length && a[l][0] < a[s][0]) s = l;
        if (r < a.length && a[r][0] < a[s][0]) s = r;
        if (s === i) break;
        const tmp = a[s]; a[s] = a[i]; a[i] = tmp;
        i = s;
      }
    }
    return top;
  }
}

const MOVE_NAME = {
  affine: "Stretch",
  similarity: "Turn and resize",
  rigid: "Turn",
};
const MOVE_COUNT = { affine: "three pins", similarity: "two pins", rigid: "one pin" };

export function describeStatus({ warp, count, placing, error }) {
  if (error) return "These pins sit on a straight line, so Stretch has nothing to solve. Move one off the line.";
  const need = Math.max(0, MIN_POINTS[warp] - count);
  if (count === 0) return `Click the photo. ${MOVE_NAME[warp]} needs ${MOVE_COUNT[warp]}.`;
  if (need === 1) return `Drop one more pin. ${MOVE_NAME[warp]} needs ${MOVE_COUNT[warp]}.`;
  if (need) return `Drop ${need} more pins. ${MOVE_NAME[warp]} needs ${MOVE_COUNT[warp]}.`;
  if (!placing) return "Drag a pin. The photo follows it.";
  return count ? "Drag a pin. Click empty space to add another." : "Click the photo to drop a pin.";
}
