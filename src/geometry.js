// Outline extraction and polygon utilities.
// Polylines/polygons are flat arrays [x0, y0, x1, y1, ...]; loops are implicitly closed.

/**
 * Sample a scalar field on a regular grid of (nx + 1) x (ny + 1) points.
 * Value at (i, j) is stored at j * (nx + 1) + i and sits at (x0 + i*h, y0 + j*h).
 */
export function sampleGrid(fn, x0, y0, h, nx, ny) {
  const w = nx + 1;
  const out = new Float64Array(w * (ny + 1));
  for (let j = 0; j <= ny; j++) {
    const y = y0 + j * h;
    for (let i = 0; i <= nx; i++) {
      let v = fn(x0 + i * h, y);
      if (v === 0) v = 1e-12; // keep "inside" strictly negative
      out[j * w + i] = v;
    }
  }
  return out;
}

/**
 * Marching squares iso-contour at level 0. Returns closed loops oriented so the
 * inside (negative values) lies on the left: outer boundaries are CCW (y up).
 */
export function marchingSquares(values, nx, ny, x0, y0, h) {
  const w = nx + 1;
  const val = (i, j) => values[j * w + i];
  const hEdge = (i, j) => 2 * (j * w + i); // (i,j) -> (i+1,j)
  const vEdge = (i, j) => 2 * (j * w + i) + 1; // (i,j) -> (i,j+1)

  const points = new Map();
  const edgePoint = (id) => {
    let p = points.get(id);
    if (p) return p;
    const base = id >> 1;
    const i = base % w;
    const j = (base - i) / w;
    const v0 = val(i, j);
    if (id & 1) {
      const v1 = val(i, j + 1);
      const t = v0 / (v0 - v1);
      p = [x0 + i * h, y0 + (j + t) * h];
    } else {
      const v1 = val(i + 1, j);
      const t = v0 / (v0 - v1);
      p = [x0 + (i + t) * h, y0 + j * h];
    }
    points.set(id, p);
    return p;
  };

  const next = new Map();
  const cv = [0, 0, 0, 0];
  const ce = [0, 0, 0, 0];
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      // corners counter-clockwise: bl, br, tr, tl
      cv[0] = val(i, j);
      cv[1] = val(i + 1, j);
      cv[2] = val(i + 1, j + 1);
      cv[3] = val(i, j + 1);
      const inside = (k) => cv[k] < 0;
      if (inside(0) === inside(1) && inside(1) === inside(2) && inside(2) === inside(3)) continue;
      ce[0] = hEdge(i, j);
      ce[1] = vEdge(i + 1, j);
      ce[2] = hEdge(i, j + 1);
      ce[3] = vEdge(i, j);
      const crossings = [];
      for (let k = 0; k < 4; k++) {
        const a = inside(k);
        const b = inside((k + 1) & 3);
        if (a !== b) crossings.push({ edge: ce[k], exit: a });
      }
      const n = crossings.length;
      if (n === 2) {
        const ex = crossings[0].exit ? crossings[0] : crossings[1];
        const en = crossings[0].exit ? crossings[1] : crossings[0];
        next.set(ex.edge, en.edge);
      } else if (n === 4) {
        const centerInside = (cv[0] + cv[1] + cv[2] + cv[3]) / 4 < 0;
        for (let m = 0; m < 4; m++) {
          if (!crossings[m].exit) continue;
          const pair = centerInside ? crossings[(m + 1) % 4] : crossings[(m + 3) % 4];
          next.set(crossings[m].edge, pair.edge);
        }
      }
    }
  }

  const loops = [];
  const visited = new Set();
  for (const start of next.keys()) {
    if (visited.has(start)) continue;
    const loop = [];
    let e = start;
    let guard = 0;
    while (!visited.has(e)) {
      visited.add(e);
      const p = edgePoint(e);
      loop.push(p[0], p[1]);
      e = next.get(e);
      if (e === undefined || ++guard > 1e7) break;
    }
    if (loop.length >= 6) loops.push(loop);
  }
  return loops;
}

/** Signed area (positive for counter-clockwise loops with y up). */
export function signedArea(poly) {
  let a = 0;
  const n = poly.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    a += poly[2 * j] * poly[2 * i + 1] - poly[2 * i] * poly[2 * j + 1];
  }
  return a / 2;
}

export function perimeter(poly) {
  let len = 0;
  const n = poly.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    len += Math.hypot(poly[2 * i] - poly[2 * j], poly[2 * i + 1] - poly[2 * j + 1]);
  }
  return len;
}

/** Even-odd point in polygon test. */
export function pointInPolygon(poly, x, y) {
  let inside = false;
  const n = poly.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[2 * i];
    const yi = poly[2 * i + 1];
    const xj = poly[2 * j];
    const yj = poly[2 * j + 1];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** Resample a closed loop to evenly spaced points (spacing is a target, not exact). */
export function resampleLoop(poly, spacing, minPoints = 12) {
  const n = poly.length / 2;
  const cum = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    cum[i + 1] = cum[i] + Math.hypot(poly[2 * j] - poly[2 * i], poly[2 * j + 1] - poly[2 * i + 1]);
  }
  const total = cum[n];
  const count = Math.max(minPoints, Math.round(total / spacing));
  const step = total / count;
  const out = new Array(count * 2);
  let seg = 0;
  for (let k = 0; k < count; k++) {
    const s = k * step;
    while (seg < n - 1 && cum[seg + 1] < s) seg++;
    const len = cum[seg + 1] - cum[seg];
    const t = len > 0 ? (s - cum[seg]) / len : 0;
    const j = (seg + 1) % n;
    out[2 * k] = poly[2 * seg] + (poly[2 * j] - poly[2 * seg]) * t;
    out[2 * k + 1] = poly[2 * seg + 1] + (poly[2 * j + 1] - poly[2 * seg + 1]) * t;
  }
  return out;
}

/** Rotate a loop's start so it begins at its lowest-y (then lowest-x) point. Keeps outlines stable. */
export function canonicalStart(poly) {
  const n = poly.length / 2;
  let best = 0;
  for (let i = 1; i < n; i++) {
    const y = poly[2 * i + 1];
    const by = poly[2 * best + 1];
    if (y < by - 1e-12 || (Math.abs(y - by) <= 1e-12 && poly[2 * i] < poly[2 * best])) best = i;
  }
  if (best === 0) return poly;
  return poly.slice(2 * best).concat(poly.slice(0, 2 * best));
}

/**
 * Outward vertex normals of a CCW loop (y up), mitred and clamped so offsets
 * stay sane at sharp corners.
 */
export function loopNormals(poly, maxMiter = 2) {
  const n = poly.length / 2;
  const out = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    const p = (i + n - 1) % n;
    const q = (i + 1) % n;
    let ax = poly[2 * i] - poly[2 * p];
    let ay = poly[2 * i + 1] - poly[2 * p + 1];
    let bx = poly[2 * q] - poly[2 * i];
    let by = poly[2 * q + 1] - poly[2 * i + 1];
    const la = Math.hypot(ax, ay) || 1;
    const lb = Math.hypot(bx, by) || 1;
    ax /= la;
    ay /= la;
    bx /= lb;
    by /= lb;
    // outward normal of a CCW edge (dx, dy) is (dy, -dx)
    let nx = ay + by;
    let ny = -ax - bx;
    const ln = Math.hypot(nx, ny);
    if (ln < 1e-9) {
      nx = ay;
      ny = -ax;
    } else {
      nx /= ln;
      ny /= ln;
    }
    const cosHalf = nx * ay - ny * ax; // dot(n, edge normal a)
    const miter = Math.min(maxMiter, 1 / Math.max(cosHalf, 1e-3));
    out[2 * i] = nx * miter;
    out[2 * i + 1] = ny * miter;
  }
  return out;
}
