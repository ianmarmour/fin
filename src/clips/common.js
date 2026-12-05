// Helpers shared by animation clips.

import { DEG, TAU, clamp, rotate } from '../math.js';

export const deg = (d) => d * DEG;
export { TAU, clamp };

/** Cubic Hermite between p0 and p1 with tangents m0, m1 (in units per unit u). */
export function hermite(p0, m0, p1, m1, u) {
  const u2 = u * u;
  const u3 = u2 * u;
  return (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1;
}

/**
 * Smooth keyframe curve. keys = [[time, value], ...] sorted by time.
 * Tangents are Catmull-Rom style but flattened at local extrema, so curves
 * hold their poses without overshooting. With `period`, the curve loops.
 */
export function curve(keys, { period } = {}) {
  const n = keys.length;
  const T = keys.map((k) => k[0]);
  const V = keys.map((k) => k[1]);
  const loop = period !== undefined;
  const m = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let tp;
    let vp;
    let tn;
    let vn;
    if (i > 0) {
      tp = T[i - 1];
      vp = V[i - 1];
    } else if (loop) {
      tp = T[n - 1] - period;
      vp = V[n - 1];
    }
    if (i < n - 1) {
      tn = T[i + 1];
      vn = V[i + 1];
    } else if (loop) {
      tn = T[0] + period;
      vn = V[0];
    }
    if (tp === undefined || tn === undefined) continue; // clamped ends ease in/out
    if ((V[i] >= vp && V[i] >= vn) || (V[i] <= vp && V[i] <= vn)) continue; // hold extrema
    m[i] = (vn - vp) / (tn - tp);
  }
  return function sample(t) {
    if (n === 1) return V[0];
    if (loop) {
      t = (((t - T[0]) % period) + period) % period + T[0];
    } else {
      if (t <= T[0]) return V[0];
      if (t >= T[n - 1]) return V[n - 1];
    }
    let i = 0;
    while (i < n - 1 && t >= T[i + 1]) i++;
    let t0 = T[i];
    let t1;
    let v1;
    let m1;
    if (i < n - 1) {
      t1 = T[i + 1];
      v1 = V[i + 1];
      m1 = m[i + 1];
    } else {
      t1 = T[0] + period;
      v1 = V[0];
      m1 = m[0];
    }
    const h = t1 - t0;
    const u = h > 0 ? (t - t0) / h : 0;
    return hermite(V[i], m[i] * h, v1, m1 * h, u);
  };
}

/** Keyframe curve whose values are given in degrees. */
export const curveDeg = (keys, opts) => {
  const c = curve(keys.map(([t, v]) => [t, v * DEG]), opts);
  return c;
};

/**
 * Where the ankle goes for a foot placed `x` from its rest spot, raised by
 * `lift`, and rolled by `roll` (positive = toes up, pivoting on the heel;
 * negative = heel up, pivoting on the ball of the foot).
 */
export function footPlacement(rig, side, x, lift, roll) {
  const f = rig.feet[side];
  const pivot = roll >= 0 ? f.heel : f.ball;
  const [rx, ry] = rotate(f.ankle[0] - pivot[0], f.ankle[1] - pivot[1], roll);
  return { x: pivot[0] + x + rx, y: pivot[1] + lift + ry, foot: f.footAngle + roll };
}

/** Plant (or lift) a foot with IK: ankle target, foot angle and toe angle. */
export function placeFoot(c, side, { x = 0, lift = 0, roll = 0, toe, mix = 1, orientMix = mix } = {}) {
  const rig = c.rig;
  const f = rig.feet[side];
  const p = footPlacement(rig, side, x, lift, roll);
  c.ik(`leg_${side}`, p.x, p.y, mix);
  // orientMix < 1 lets the foot hang from the shin (relaxed) instead of holding a world angle
  c.orient(`foot_${side}`, p.foot, orientMix);
  // toes stay flat on the ground while the heel is up, and follow the foot once airborne
  const follow = roll < 0 ? clamp(lift / (f.toeLen * 0.6), 0, 1) : 1;
  c.orient(`toe_${side}`, toe ?? f.toeAngle + roll * follow, orientMix);
  return p;
}

/** Keep the head at its rest world angle (plus an optional tilt). */
export function levelHead(c, tilt = 0, mix = 1) {
  c.orient('head', c.rig.restAngle('head') + tilt, mix);
}

/** Model-space rest position of a bone head. */
export const rest = (c, bone) => c.rig.skeleton.restHead(bone);

/** Phase in [0, 1) of time t within a period. */
export const phase = (t, period) => ((t % period) + period) % period / period;
