// 2D signed distance functions for the body-shape primitives.
// Negative inside, positive outside, units are model units (metres).

export function sdCircle(px, py, cx, cy, r) {
  return Math.hypot(px - cx, py - cy) - r;
}

/** Approximate ellipse distance (exact on the axes, very close elsewhere). */
export function sdEllipse(px, py, cx, cy, rx, ry, rot = 0) {
  let dx = px - cx;
  let dy = py - cy;
  if (rot) {
    const c = Math.cos(rot);
    const s = Math.sin(rot);
    const x = c * dx + s * dy;
    dy = -s * dx + c * dy;
    dx = x;
  }
  const k0 = Math.hypot(dx / rx, dy / ry);
  const k1 = Math.hypot(dx / (rx * rx), dy / (ry * ry));
  if (k1 < 1e-12) return -Math.min(rx, ry);
  return (k0 * (k0 - 1)) / k1;
}

/**
 * Round cone ("uneven capsule"): the union of all circles swept from
 * centre a (radius ra) to centre b (radius rb). Exact distance.
 */
export function sdRoundCone(px, py, ax, ay, bx, by, ra, rb) {
  const dx = bx - ax;
  const dy = by - ay;
  const h = Math.hypot(dx, dy);
  if (h < 1e-9 || Math.abs(ra - rb) >= h) {
    return Math.min(Math.hypot(px - ax, py - ay) - ra, Math.hypot(px - bx, py - by) - rb);
  }
  const ux = dx / h;
  const uy = dy / h;
  const rx = px - ax;
  const ry = py - ay;
  const qy = rx * ux + ry * uy; // along the axis
  const qx = Math.abs(-rx * uy + ry * ux); // across the axis
  const b = (ra - rb) / h;
  const a = Math.sqrt(1 - b * b);
  const k = -b * qx + a * qy;
  if (k < 0) return Math.hypot(qx, qy) - ra;
  if (k > a * h) return Math.hypot(qx, qy - h) - rb;
  return qx * a + qy * b - ra;
}

/** Polynomial smooth minimum: blends two distances over a band of width k. */
export function smin(a, b, k) {
  if (k <= 0) return Math.min(a, b);
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

/**
 * Evaluate one primitive.
 * Primitive shapes:
 *   { type: 'circle',  c: [x, y], r }
 *   { type: 'ellipse', c: [x, y], rx, ry, rot }
 *   { type: 'cone',    a: [x, y], b: [x, y], ra, rb }
 */
export function evalPrimitive(p, x, y) {
  switch (p.type) {
    case 'circle':
      return sdCircle(x, y, p.c[0], p.c[1], p.r);
    case 'ellipse':
      return sdEllipse(x, y, p.c[0], p.c[1], p.rx, p.ry, p.rot || 0);
    case 'cone':
      return sdRoundCone(x, y, p.a[0], p.a[1], p.b[0], p.b[1], p.ra, p.rb);
    default:
      throw new Error(`unknown primitive type: ${p.type}`);
  }
}

/** Smooth union of a list of primitives. `blend` is the default smoothing width. */
export function evalShape(prims, blend, x, y) {
  let d = evalPrimitive(prims[0], x, y);
  for (let i = 1; i < prims.length; i++) {
    const p = prims[i];
    d = smin(d, evalPrimitive(p, x, y), p.blend ?? blend);
  }
  return d;
}

/** Axis-aligned bounds of a primitive list: [minX, minY, maxX, maxY]. */
export function primitiveBounds(prims) {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  const grow = (x, y, r) => {
    x0 = Math.min(x0, x - r);
    y0 = Math.min(y0, y - r);
    x1 = Math.max(x1, x + r);
    y1 = Math.max(y1, y + r);
  };
  for (const p of prims) {
    if (p.type === 'circle') grow(p.c[0], p.c[1], p.r);
    else if (p.type === 'ellipse') grow(p.c[0], p.c[1], Math.max(p.rx, p.ry));
    else if (p.type === 'cone') {
      grow(p.a[0], p.a[1], p.ra);
      grow(p.b[0], p.b[1], p.rb);
    }
  }
  return [x0, y0, x1, y1];
}
