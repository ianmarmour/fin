// Small math toolkit: scalars, angles, 2D affine matrices and a seeded RNG.
//
// Matrices are 2D affine transforms stored as 6 numbers [a, b, c, d, e, f]:
//   x' = a*x + c*y + e
//   y' = b*x + d*y + f
// i.e. column-major [[a c e], [b d f], [0 0 1]].

export const TAU = Math.PI * 2;
export const DEG = Math.PI / 180;

export const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
export const lerp = (a, b, t) => a + (b - a) * t;

export function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Wrap an angle to [-PI, PI). */
export function wrapAngle(a) {
  a = (a + Math.PI) % TAU;
  if (a < 0) a += TAU;
  return a - Math.PI;
}

export const lerpAngle = (a, b, t) => a + wrapAngle(b - a) * t;

export function matIdentity() {
  return [1, 0, 0, 1, 0, 0];
}

/** Translate * Rotate * Scale. */
export function matTRS(x, y, rot, sx = 1, sy = 1, out = new Array(6)) {
  const cs = Math.cos(rot);
  const sn = Math.sin(rot);
  out[0] = cs * sx;
  out[1] = sn * sx;
  out[2] = -sn * sy;
  out[3] = cs * sy;
  out[4] = x;
  out[5] = y;
  return out;
}

/** out = m * n (apply n first, then m). Safe when out aliases m or n. */
export function matMul(m, n, out = new Array(6)) {
  const a = m[0] * n[0] + m[2] * n[1];
  const b = m[1] * n[0] + m[3] * n[1];
  const c = m[0] * n[2] + m[2] * n[3];
  const d = m[1] * n[2] + m[3] * n[3];
  const e = m[0] * n[4] + m[2] * n[5] + m[4];
  const f = m[1] * n[4] + m[3] * n[5] + m[5];
  out[0] = a;
  out[1] = b;
  out[2] = c;
  out[3] = d;
  out[4] = e;
  out[5] = f;
  return out;
}

export function matInvert(m, out = new Array(6)) {
  const [a, b, c, d, e, f] = m;
  const det = a * d - b * c;
  if (Math.abs(det) < 1e-15) throw new Error('matInvert: singular matrix');
  const id = 1 / det;
  out[0] = d * id;
  out[1] = -b * id;
  out[2] = -c * id;
  out[3] = a * id;
  out[4] = (c * f - d * e) * id;
  out[5] = (b * e - a * f) * id;
  return out;
}

export function matApply(m, x, y) {
  return [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];
}

/** Rotation angle of the matrix x-axis. */
export const matAngle = (m) => Math.atan2(m[1], m[0]);

/** Rotate (x, y) by angle a. */
export function rotate(x, y, a) {
  const cs = Math.cos(a);
  const sn = Math.sin(a);
  return [x * cs - y * sn, x * sn + y * cs];
}

/** FNV-1a hash so string seeds work too. */
export function hashSeed(seed) {
  if (typeof seed === 'number' && Number.isFinite(seed)) return seed >>> 0 || 1;
  const s = String(seed);
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0 || 1;
}

/** Deterministic PRNG (mulberry32). Returns floats in [0, 1). */
export function createRng(seed) {
  let s = hashSeed(seed);
  return function rng() {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
