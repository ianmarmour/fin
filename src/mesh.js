// Turns a body part's shape primitives into a skinned mesh:
//   distance field -> marching squares outline -> conforming Delaunay mesh -> skin weights.

import { evalShape, evalPrimitive, primitiveBounds, smin } from './sdf.js';
import { sampleGrid, marchingSquares, signedArea, resampleLoop, canonicalStart, pointInPolygon } from './geometry.js';
import { triangulatePolygon } from './triangulate.js';

export const MAX_INFLUENCES = 4;

/**
 * Signed distance of a whole part: smooth union of its primitives, optionally
 * cut flat by a floor plane (so soles sit exactly on the ground).
 */
export function partShape(part, blend, cell) {
  const { prims, floor } = part;
  if (floor === undefined) return (x, y) => evalShape(prims, blend, x, y);
  const k = cell * 1.5;
  return (x, y) => -smin(-evalShape(prims, blend, x, y), y - floor, k);
}

/** Largest counter-clockwise loop of a distance field over the given bounds. */
export function traceOutline(shape, bounds, blend, cell) {
  const [bx0, by0, bx1, by1] = bounds;
  const pad = 3 * cell + blend;
  const x0 = bx0 - pad;
  const y0 = by0 - pad;
  const nx = Math.ceil((bx1 - bx0 + 2 * pad) / cell);
  const ny = Math.ceil((by1 - by0 + 2 * pad) / cell);
  const grid = sampleGrid(shape, x0, y0, cell, nx, ny);
  const loops = marchingSquares(grid, nx, ny, x0, y0, cell);
  let best = null;
  let bestArea = 0;
  for (const loop of loops) {
    const a = signedArea(loop);
    if (a > bestArea) {
      bestArea = a;
      best = loop;
    }
  }
  if (!best) throw new Error('part produced no outline');
  return best;
}

/** Hex-ish lattice of points well inside the shape (keeps the mesh from folding at joints). */
function interiorPoints(shape, bounds, outline, spacing) {
  const [bx0, by0, bx1, by1] = bounds;
  const pts = [];
  const rowH = spacing * Math.sqrt(3) / 2;
  let row = 0;
  for (let y = by0 + rowH / 2; y < by1; y += rowH, row++) {
    const off = row % 2 ? spacing / 2 : 0;
    for (let x = bx0 + off; x < bx1; x += spacing) {
      // deterministic jitter avoids co-circular points in the Delaunay step
      const jx = x + Math.sin(row * 12.9898 + x * 78.233) * spacing * 0.02;
      const jy = y + Math.cos(row * 39.346 + x * 11.135) * spacing * 0.02;
      if (shape(jx, jy) < -spacing * 0.55 && pointInPolygon(outline, jx, jy)) pts.push(jx, jy);
    }
  }
  return pts;
}

/**
 * Skin weights from the primitives themselves: every primitive is bound to a bone,
 * and a vertex is weighted toward the primitives it is most "inside" (softmin of
 * their distances). Weights therefore blend exactly where shapes blend.
 */
export function computeWeights(vertices, prims, skeleton, tau, capPenalty = 1.5) {
  const n = vertices.length / 2;
  const joints = new Uint16Array(n * MAX_INFLUENCES);
  const weights = new Float32Array(n * MAX_INFLUENCES);
  const boneOf = prims.map((p) => skeleton.index(p.bone));
  // segment axes of cones: past either end of its segment a cone loses its claim,
  // so a joint's far side follows the next bone (crisp hinges, no sole dipping)
  const axes = prims.map((p) => {
    if (p.type !== 'cone') return null;
    const len = Math.hypot(p.b[0] - p.a[0], p.b[1] - p.a[1]);
    return len > 1e-9 ? { ax: p.a[0], ay: p.a[1], dx: (p.b[0] - p.a[0]) / len, dy: (p.b[1] - p.a[1]) / len, len } : null;
  });
  const dist = new Float64Array(prims.length);
  for (let v = 0; v < n; v++) {
    const x = vertices[2 * v];
    const y = vertices[2 * v + 1];
    let dmin = Infinity;
    for (let k = 0; k < prims.length; k++) {
      let d = evalPrimitive(prims[k], x, y);
      const a = axes[k];
      if (a) {
        const s = (x - a.ax) * a.dx + (y - a.ay) * a.dy;
        d += capPenalty * Math.max(0, -s, s - a.len);
      }
      dist[k] = d;
      if (d < dmin) dmin = d;
    }
    const acc = new Map();
    for (let k = 0; k < prims.length; k++) {
      const w = Math.exp(-(dist[k] - dmin) / tau);
      if (w < 1e-4) continue;
      acc.set(boneOf[k], (acc.get(boneOf[k]) || 0) + w);
    }
    const top = [...acc.entries()].sort((a, b) => b[1] - a[1]).slice(0, MAX_INFLUENCES);
    let sum = top.reduce((s, e) => s + e[1], 0);
    // drop negligible influences, then renormalise
    const kept = top.filter((e) => e[1] / sum >= 0.01);
    sum = kept.reduce((s, e) => s + e[1], 0);
    kept.forEach(([bone, w], k) => {
      joints[v * MAX_INFLUENCES + k] = bone;
      weights[v * MAX_INFLUENCES + k] = w / sum;
    });
  }
  return { joints, weights };
}

/**
 * Build a skinned mesh for one part.
 * @returns {{ name, vertices: Float64Array, outlineCount: number, triangles: Uint32Array,
 *             joints: Uint16Array, weights: Float32Array, bones: number[] }}
 */
export function buildPartMesh(part, skeleton, opts) {
  const { cell, spacing, interior, blend, tau } = opts;
  const shape = partShape(part, blend, cell);
  const bounds = primitiveBounds(part.prims);
  const raw = traceOutline(shape, bounds, blend, cell);
  const outline = canonicalStart(resampleLoop(raw, spacing));
  const inner = interiorPoints(shape, bounds, outline, interior);
  const tri = triangulatePolygon(outline, inner);
  const vertices = Float64Array.from(tri.vertices);
  const { joints, weights } = computeWeights(vertices, part.prims, skeleton, tau);
  const bones = [...new Set(part.prims.map((p) => skeleton.index(p.bone)))].sort((a, b) => a - b);
  return {
    name: part.name,
    vertices,
    outlineCount: tri.outlineCount,
    triangles: Uint32Array.from(tri.triangles),
    joints,
    weights,
    bones,
    prims: part.prims,
  };
}

/**
 * Linear blend skinning. Writes deformed xy positions of the first `count`
 * vertices (defaults to all) into `out`.
 */
export function skinVertices(mesh, skin, out, count = mesh.vertices.length / 2) {
  const V = mesh.vertices;
  const J = mesh.joints;
  const W = mesh.weights;
  for (let v = 0; v < count; v++) {
    const x = V[2 * v];
    const y = V[2 * v + 1];
    let ox = 0;
    let oy = 0;
    for (let k = 0; k < MAX_INFLUENCES; k++) {
      const w = W[v * MAX_INFLUENCES + k];
      if (w === 0) continue;
      const o = J[v * MAX_INFLUENCES + k] * 6;
      ox += w * (skin[o] * x + skin[o + 2] * y + skin[o + 4]);
      oy += w * (skin[o + 1] * x + skin[o + 3] * y + skin[o + 5]);
    }
    out[2 * v] = ox;
    out[2 * v + 1] = oy;
  }
  return out;
}
