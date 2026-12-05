// Delaunay triangulation (Bowyer–Watson) plus a conforming wrapper that makes
// sure every outline edge survives, so the mesh exactly fills the outline.

import { pointInPolygon } from './geometry.js';

/**
 * Delaunay triangulation of a flat point array. Returns a flat array of
 * counter-clockwise index triples.
 */
export function delaunay(pts) {
  const n = pts.length / 2;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    minX = Math.min(minX, pts[2 * i]);
    maxX = Math.max(maxX, pts[2 * i]);
    minY = Math.min(minY, pts[2 * i + 1]);
    maxY = Math.max(maxY, pts[2 * i + 1]);
  }
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const m = Math.max(maxX - minX, maxY - minY, 1e-6) * 20;
  const P = new Float64Array(pts.length + 6);
  P.set(pts);
  P[2 * n] = cx - m;
  P[2 * n + 1] = cy - m;
  P[2 * n + 2] = cx + m;
  P[2 * n + 3] = cy - m;
  P[2 * n + 4] = cx;
  P[2 * n + 5] = cy + m;

  // triangle store: vertices + cached circumcircle
  let tris = [];
  const makeTri = (a, b, c) => {
    const ax = P[2 * a];
    const ay = P[2 * a + 1];
    const bx = P[2 * b];
    const by = P[2 * b + 1];
    const qx = P[2 * c];
    const qy = P[2 * c + 1];
    const d = 2 * (ax * (by - qy) + bx * (qy - ay) + qx * (ay - by));
    let ux;
    let uy;
    let r2;
    if (Math.abs(d) < 1e-300) {
      ux = (ax + bx + qx) / 3;
      uy = (ay + by + qy) / 3;
      r2 = Infinity;
    } else {
      const a2 = ax * ax + ay * ay;
      const b2 = bx * bx + by * by;
      const c2 = qx * qx + qy * qy;
      ux = (a2 * (by - qy) + b2 * (qy - ay) + c2 * (ay - by)) / d;
      uy = (a2 * (qx - bx) + b2 * (ax - qx) + c2 * (bx - ax)) / d;
      r2 = (ax - ux) ** 2 + (ay - uy) ** 2;
    }
    return { a, b, c, ux, uy, r2 };
  };
  tris.push(makeTri(n, n + 1, n + 2));

  const edgeKey = (a, b) => (a < b ? a * 1048576 + b : b * 1048576 + a);
  for (let i = 0; i < n; i++) {
    const px = P[2 * i];
    const py = P[2 * i + 1];
    const keep = [];
    const edges = new Map();
    for (const t of tris) {
      const dx = px - t.ux;
      const dy = py - t.uy;
      if (dx * dx + dy * dy < t.r2) {
        for (const [u, v] of [
          [t.a, t.b],
          [t.b, t.c],
          [t.c, t.a],
        ]) {
          const k = edgeKey(u, v);
          if (edges.has(k)) edges.set(k, null);
          else edges.set(k, [u, v]);
        }
      } else keep.push(t);
    }
    for (const e of edges.values()) if (e) keep.push(makeTri(e[0], e[1], i));
    tris = keep;
  }

  const out = [];
  for (const t of tris) {
    if (t.a >= n || t.b >= n || t.c >= n) continue;
    out.push(t.a, t.b, t.c);
  }
  return out;
}

/**
 * Triangulate the inside of a CCW outline with optional interior points.
 * Outline edges missing from the Delaunay triangulation are split until they
 * appear (conforming Delaunay), so the returned outline may have gained points.
 *
 * Returns { vertices, triangles, outlineCount } where the first outlineCount
 * vertices are the (possibly refined) outline in order.
 */
export function triangulatePolygon(outline, interior = [], maxRounds = 8) {
  let poly = outline.slice();
  let triangles = [];
  let verts = [];
  for (let round = 0; round <= maxRounds; round++) {
    verts = poly.concat(interior);
    const all = delaunay(verts);
    const nOut = poly.length / 2;
    const edgeSet = new Set();
    triangles = [];
    for (let t = 0; t < all.length; t += 3) {
      const a = all[t];
      const b = all[t + 1];
      const c = all[t + 2];
      const cx = (verts[2 * a] + verts[2 * b] + verts[2 * c]) / 3;
      const cy = (verts[2 * a + 1] + verts[2 * b + 1] + verts[2 * c + 1]) / 3;
      if (!pointInPolygon(poly, cx, cy)) continue;
      triangles.push(a, b, c);
      edgeSet.add(a < b ? `${a},${b}` : `${b},${a}`);
      edgeSet.add(b < c ? `${b},${c}` : `${c},${b}`);
      edgeSet.add(c < a ? `${c},${a}` : `${a},${c}`);
    }
    const missing = [];
    for (let i = 0; i < nOut; i++) {
      const j = (i + 1) % nOut;
      const key = i < j ? `${i},${j}` : `${j},${i}`;
      if (!edgeSet.has(key)) missing.push(i);
    }
    if (missing.length === 0 || round === maxRounds) break;
    // split missing edges at their midpoints (back to front keeps indices valid)
    for (let k = missing.length - 1; k >= 0; k--) {
      const i = missing[k];
      const j = (i + 1) % nOut;
      const mx = (poly[2 * i] + poly[2 * j]) / 2;
      const my = (poly[2 * i + 1] + poly[2 * j + 1]) / 2;
      poly.splice(2 * i + 2, 0, mx, my);
    }
  }
  return { vertices: verts, triangles, outlineCount: poly.length / 2 };
}
