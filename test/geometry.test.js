import test from 'node:test';
import assert from 'node:assert/strict';
import { sdCircle, sdRoundCone, smin } from '../src/sdf.js';
import { sampleGrid, marchingSquares, signedArea, perimeter, resampleLoop, pointInPolygon } from '../src/geometry.js';
import { delaunay, triangulatePolygon } from '../src/triangulate.js';
import { matTRS, matMul, matInvert, matApply } from '../src/math.js';

const triArea = (v, a, b, c) =>
  ((v[2 * b] - v[2 * a]) * (v[2 * c + 1] - v[2 * a + 1]) - (v[2 * c] - v[2 * a]) * (v[2 * b + 1] - v[2 * a + 1])) / 2;

test('signed distance primitives', () => {
  assert.equal(sdCircle(3, 4, 0, 0, 5), 0);
  assert.ok(sdCircle(0, 0, 0, 0, 1) < 0);
  // round cone with equal radii is a capsule
  assert.ok(Math.abs(sdRoundCone(0.5, 0.3, 0, 0, 1, 0, 0.1, 0.1) - 0.2) < 1e-12);
  assert.ok(Math.abs(sdRoundCone(-0.3, 0, 0, 0, 1, 0, 0.1, 0.1) - 0.2) < 1e-12);
  // smooth min never exceeds the hard min and equals it far from the seam
  assert.ok(smin(0.3, 0.31, 0.1) < 0.3);
  assert.equal(smin(0, 5, 0.1), 0);
});

test('marching squares traces a circle as one CCW loop', () => {
  const r = 1;
  const h = 0.02;
  const n = 140;
  const grid = sampleGrid((x, y) => Math.hypot(x, y) - r, -1.4, -1.4, h, n, n);
  const loops = marchingSquares(grid, n, n, -1.4, -1.4, h);
  assert.equal(loops.length, 1);
  const area = signedArea(loops[0]);
  assert.ok(area > 0, 'counter-clockwise');
  assert.ok(Math.abs(area - Math.PI) / Math.PI < 0.003, `area ${area}`);
  assert.ok(Math.abs(perimeter(loops[0]) - 2 * Math.PI) / (2 * Math.PI) < 0.003);
});

test('resampleLoop spaces points evenly', () => {
  const sq = [0, 0, 1, 0, 1, 1, 0, 1];
  const out = resampleLoop(sq, 0.1);
  assert.equal(out.length / 2, 40);
  for (let i = 0; i < 40; i++) {
    const j = (i + 1) % 40;
    const d = Math.hypot(out[2 * j] - out[2 * i], out[2 * j + 1] - out[2 * i + 1]);
    assert.ok(d > 0.07 && d < 0.1 + 1e-9, `gap ${d}`);
  }
});

test('delaunay covers the convex hull', () => {
  const pts = [];
  let s = 1;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 200; i++) pts.push(rnd(), rnd());
  pts.push(-0.1, -0.1, 1.1, -0.1, 1.1, 1.1, -0.1, 1.1);
  const tris = delaunay(pts);
  let area = 0;
  for (let t = 0; t < tris.length; t += 3) {
    const a = triArea(pts, tris[t], tris[t + 1], tris[t + 2]);
    assert.ok(a > 0, 'CCW, non-degenerate');
    area += a;
  }
  assert.ok(Math.abs(area - 1.44) < 1e-9, `area ${area}`);
});

test('conforming triangulation fills a non-convex polygon exactly', () => {
  // an L shape, resampled densely so Delaunay alone would not keep its edges
  const L = resampleLoop([0, 0, 2, 0, 2, 0.5, 0.5, 0.5, 0.5, 2, 0, 2], 0.07);
  const interior = [];
  for (let y = 0.1; y < 2; y += 0.13) for (let x = 0.1; x < 2; x += 0.13) if (pointInPolygon(L, x, y)) interior.push(x + y * 1e-3, y);
  const { vertices, triangles, outlineCount } = triangulatePolygon(L, interior);
  assert.ok(outlineCount >= L.length / 2);
  const ring = vertices.slice(0, outlineCount * 2);
  let area = 0;
  for (let t = 0; t < triangles.length; t += 3) area += triArea(vertices, triangles[t], triangles[t + 1], triangles[t + 2]);
  assert.ok(Math.abs(area - signedArea(ring)) < 1e-9, `mesh area ${area} vs outline ${signedArea(ring)}`);
  // every outline edge is a mesh edge
  const edges = new Set();
  for (let t = 0; t < triangles.length; t += 3)
    for (let k = 0; k < 3; k++) edges.add(`${triangles[t + k]},${triangles[t + ((k + 1) % 3)]}`);
  for (let i = 0; i < outlineCount; i++) assert.ok(edges.has(`${i},${(i + 1) % outlineCount}`), `outline edge ${i}`);
});

test('affine matrices', () => {
  const a = matTRS(1, 2, 0.7, 2, 0.5);
  const b = matTRS(-3, 0.4, -1.1);
  const ab = matMul(a, b);
  const p = matApply(ab, 0.3, -0.8);
  const q = matApply(a, ...matApply(b, 0.3, -0.8));
  assert.ok(Math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-12);
  const back = matApply(matInvert(ab), ...p);
  assert.ok(Math.hypot(back[0] - 0.3, back[1] + 0.8) < 1e-12);
});
