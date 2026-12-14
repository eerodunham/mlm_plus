import { spawnSync } from "node:child_process";
import { makeGrid, prepareEuclidean, applyDeform } from "../js/mls.mjs";

const py = spawnSync("python3", ["-c", `
import json, sys
sys.path.insert(0, "python")
import numpy as np
from utils import compute_grid, precompute_weights, compute_constants_from_points, deform_euclidean
w, h = 100, 80
step = 10
grid = compute_grid(h, w, step)
P = np.array([[20, 18], [75, 22], [48, 64]], np.float64)
Q = np.array([[20, 18], [75, 22], [62, 74]], np.float64)
wt, wn = precompute_weights(P, grid, "euclidean", alpha=1.0)
out = {}
for mode in ("affine", "similarity", "rigid"):
    A, vbl = compute_constants_from_points(P, grid, wt, wn, mode=mode)
    dest = deform_euclidean(A, wn, Q, mode, vbl)
    out[mode] = dest.reshape(-1).tolist()
print(json.dumps({"shape": list(grid.shape), "out": out}))
`], { encoding: "utf8" });

if (py.status !== 0) {
  console.error(py.stderr);
  process.exit(1);
}
const ref = JSON.parse(py.stdout);
const [gh, gw] = ref.shape;
const grid = makeGrid(100, 80, 10);
if (grid.ny !== gh || grid.nx !== gw) {
  console.error("grid mismatch", grid.ny, grid.nx, gh, gw);
  process.exit(1);
}
const points = new Float64Array([20, 18, 75, 22, 48, 64]);
const targets = new Float64Array([20, 18, 75, 22, 62, 74]);
let failed = false;
for (const mode of ["affine", "similarity", "rigid"]) {
  const model = prepareEuclidean(grid, points, mode, "euclidean", { alpha: 1 });
  if (model.error) {
    console.error(mode, "fit error");
    failed = true;
    continue;
  }
  const dest = applyDeform(model, targets);
  const want = ref.out[mode];
  let max = 0;
  for (let i = 0; i < dest.length; i++) max = Math.max(max, Math.abs(dest[i] - want[i]));
  console.log(mode, "max abs", max.toExponential(2));
  if (max > 1e-4) failed = true;
}
process.exit(failed ? 1 : 0);
