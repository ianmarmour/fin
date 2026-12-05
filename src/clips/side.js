// Animation clips for the side (profile) view. The character faces +x;
// positive rotations are counter-clockwise, so for a hanging arm "forward" is
// positive and for an upright spine "lean forward" is negative.

import { smoothstep, lerp } from '../math.js';
import { deg, TAU, hermite, curve, curveDeg, footPlacement, placeFoot, levelHead, rest } from './common.js';

/** Lean the upper body (positive = forward), spread over spine and chest. */
function lean(c, a) {
  c.rot('spine', -a * 0.45);
  c.rot('chest', -a * 0.55);
}

/** Model-space hip-joint height at rest. */
const hipRestY = (rig) => rig.skeleton.restHead('thigh_r')[1];

function restClip() {
  return { name: 'rest', duration: 1, loop: true, sample() {} };
}

function idle(rig) {
  const d = rig.dims;
  const D = 3.2;
  return {
    name: 'idle',
    duration: D,
    loop: true,
    sample(t, c) {
      const p = (TAU * t) / D;
      const br = Math.sin(p);
      c.move('hips', d.B * 0.002 * Math.sin(p + 1), -d.B * 0.008 - d.B * 0.003 * (1 - Math.cos(p)) * 0.5);
      c.rot('hips', deg(0.6) * Math.sin(p + 0.5));
      lean(c, deg(1) - deg(1.2) * br);
      c.rot('shoulder_r', deg(1) * br);
      c.rot('shoulder_l', deg(1) * br);
      for (const [s, ph] of [['r', 0.4], ['l', 1.1]]) {
        c.rot(`upper_arm_${s}`, deg(2.5) * Math.sin(p + ph));
        c.rot(`forearm_${s}`, deg(4) + deg(2.5) * Math.sin(p + ph + 0.7));
        c.rot(`hand_${s}`, deg(3) * Math.sin(p + ph + 1.4));
      }
      levelHead(c, deg(1.5) * Math.sin(p + 2));
      placeFoot(c, 'l', { x: d.B * 0.05 });
      placeFoot(c, 'r', { x: -d.B * 0.035 });
    },
  };
}

/**
 * Procedural locomotion cycle (walk / run). Feet follow stance + swing
 * trajectories with heel strike and toe roll, legs are solved with IK, and the
 * hip height is chosen so every planted foot is reachable.
 */
function locomotion(rig, o) {
  const d = rig.dims;
  const T = o.duration;
  const S = o.stance;
  const L = o.stride * d.legLen;
  const v = L / (S * T); // ground speed (m/s)
  const center = o.center * d.legLen;
  const liftH = o.lift * d.legLen;
  const bob = o.bob * d.legLen;
  const hipShift = o.hipShift * d.legLen;
  const reach = (d.thigh + d.shin) * 0.992;
  const hipY0 = hipRestY(rig);
  // with swingTan = 1 feet are exactly stationary on the ground at lift-off and touch-down
  const swingTan = -v * (1 - S) * T * o.swingTan;

  function foot(psi) {
    if (psi < S) {
      const u = psi / S;
      let roll = 0;
      if (u < o.heelFlat) roll = o.heelStrike * (1 - smoothstep(0, o.heelFlat, u));
      else if (u > o.heelOff) roll = -o.toeOff * smoothstep(o.heelOff, 1, u);
      return { x: center + L / 2 - u * L, lift: 0, roll, u, stance: true };
    }
    const u = (psi - S) / (1 - S);
    const x = hermite(center - L / 2, swingTan, center + L / 2, swingTan, u);
    const lift = liftH * Math.pow(Math.sin(Math.PI * Math.pow(u, o.liftSkew)), o.liftPow);
    const roll = lerp(-o.toeOff, o.heelStrike, smoothstep(0, 0.8, u)) + o.swingRoll * Math.sin(Math.PI * u);
    // mid-swing the foot relaxes and hangs from the shin, then re-aims for the heel strike
    const relax = o.relax * Math.pow(Math.sin(Math.PI * Math.min(1, u / 0.85)), 0.7);
    return { x, lift, roll, u, stance: false, orientMix: 1 - relax };
  }
  const hipShape = (phi) => -Math.cos(2 * TAU * (phi - o.lowPhase));

  // highest base hip height that keeps every near-ground foot reachable
  let base = hipY0 - o.crouch * d.legLen - bob;
  for (let k = 0; k < 200; k++) {
    const phi = k / 200;
    for (const off of [0, 0.5]) {
      const f = foot((phi + off) % 1);
      if (f.lift > liftH * 0.25) continue;
      const a = footPlacement(rig, 'r', f.x + hipShift, f.lift, f.roll);
      const dx = a.x - hipShift;
      if (Math.abs(dx) >= reach) continue;
      const maxHip = a.y + Math.sqrt(reach * reach - dx * dx);
      base = Math.min(base, maxHip - bob * hipShape(phi));
    }
  }

  return {
    name: o.name,
    duration: T,
    loop: true,
    speed: v,
    sample(t, c) {
      const phi = (((t / T) % 1) + 1) % 1;
      const y = base + bob * hipShape(phi);
      c.move('hips', hipShift, y - hipY0);
      c.rot('hips', deg(o.pelvisTilt) * Math.sin(2 * TAU * (phi - o.lowPhase)));
      lean(c, deg(o.lean) + deg(o.leanBob) * hipShape(phi));
      for (const [side, off] of [['r', 0], ['l', 0.5]]) {
        const f = foot((phi + off) % 1);
        placeFoot(c, side, { x: f.x + hipShift, lift: f.lift, roll: f.roll, orientMix: f.orientMix ?? 1 });
        if (!f.stance) c.rot(`foot_${side}`, -deg(o.swingFlex) * (1 - (f.orientMix ?? 1)));
        // arms swing against the legs
        const swing = -Math.cos(TAU * (phi + off - o.armLag));
        c.rot(`shoulder_${side}`, deg(o.shoulderSwing) * swing);
        c.rot(`upper_arm_${side}`, deg(o.armBase) + deg(o.armSwing) * swing);
        c.rot(`forearm_${side}`, deg(o.elbow) + deg(o.elbowSwing) * Math.max(0, swing));
        c.rot(`hand_${side}`, deg(o.wrist) * Math.sin(TAU * (phi + off - o.armLag - 0.1)));
      }
      levelHead(c, deg(o.headTilt) - deg(o.headBob) * hipShape(phi));
    },
  };
}

function walk(rig) {
  return locomotion(rig, {
    name: 'walk',
    duration: 1.04,
    stance: 0.6,
    stride: 0.74,
    center: 0,
    lift: 0.075,
    liftSkew: 0.85,
    liftPow: 1,
    bob: 0.022,
    crouch: 0.005,
    hipShift: 0.01,
    lowPhase: 0.05,
    heelStrike: deg(16),
    heelFlat: 0.16,
    heelOff: 0.55,
    toeOff: deg(32),
    swingRoll: deg(6),
    relax: 0.5,
    swingFlex: 0,
    swingTan: 1,
    pelvisTilt: 1.5,
    lean: 3,
    leanBob: 0.6,
    armBase: 0,
    armSwing: 19,
    armLag: 0.06,
    shoulderSwing: 2,
    elbow: 10,
    elbowSwing: 16,
    wrist: 6,
    headTilt: 0,
    headBob: 1.2,
  });
}

function run(rig) {
  return locomotion(rig, {
    name: 'run',
    duration: 0.66,
    stance: 0.36,
    stride: 1.02,
    center: -0.1,
    lift: 0.3,
    liftSkew: 0.7,
    liftPow: 0.9,
    bob: 0.04,
    crouch: 0.04,
    hipShift: 0.03,
    lowPhase: 0.18,
    heelStrike: deg(8),
    heelFlat: 0.2,
    heelOff: 0.45,
    toeOff: deg(40),
    swingRoll: deg(12),
    relax: 0.9,
    swingFlex: 10,
    swingTan: 0.55,
    pelvisTilt: 2.5,
    lean: 12,
    leanBob: 1.5,
    armBase: 6,
    armSwing: 40,
    armLag: 0.04,
    shoulderSwing: 5,
    elbow: 82,
    elbowSwing: 22,
    wrist: 8,
    headTilt: -2,
    headBob: 2,
  });
}

function jump(rig) {
  const d = rig.dims;
  const t0 = 0.42; // take-off
  const t1 = 1.02; // touch-down
  const height = 0.36 * d.legLen;
  const crouch = curve([[0, 0], [0.3, 1], [t0, -0.05], [0.6, 0], [t1, 0], [1.17, 0.85], [1.5, 0]]);
  const tuck = curve([[t0, 0], [0.62, 1], [0.82, 0.75], [0.98, 0.08], [t1, 0]]);
  const roll = curveDeg([[0, 0], [0.3, 0], [0.37, -22], [t0, -42], [0.6, -18], [0.85, -8], [0.98, -22], [t1, -18], [1.1, 0]]);
  const leanC = curveDeg([[0, 0], [0.3, 30], [t0, -4], [0.72, 6], [t1, 10], [1.17, 26], [1.5, 0]]);
  const arm = curveDeg([[0, 0], [0.3, -52], [t0, 125], [0.7, 150], [t1, 40], [1.17, -22], [1.5, 0]]);
  const elbow = curveDeg([[0, 5], [0.3, 14], [t0, 8], [0.7, 32], [1.17, 22], [1.5, 5]]);
  return {
    name: 'jump',
    duration: 1.5,
    loop: false,
    sample(t, c) {
      const s = (t - t0) / (t1 - t0);
      const air = s > 0 && s < 1 ? 4 * height * s * (1 - s) : 0;
      c.move('hips', 0, -crouch(t) * 0.22 * d.legLen + air);
      lean(c, leanC(t));
      const k = tuck(t);
      placeFoot(c, 'l', { x: d.B * 0.035 + k * 0.08 * d.legLen, lift: air + k * 0.3 * d.legLen, roll: roll(t) });
      placeFoot(c, 'r', { x: -d.B * 0.02 + k * 0.05 * d.legLen, lift: air + k * 0.3 * d.legLen, roll: roll(t - 0.02) });
      for (const [s2, lag] of [['r', 0], ['l', 0.03]]) {
        c.rot(`upper_arm_${s2}`, arm(t - lag));
        c.rot(`forearm_${s2}`, elbow(t - lag));
      }
      levelHead(c, -leanC(t) * 0.25);
    },
  };
}

function crouchClip(rig) {
  const d = rig.dims;
  const D = 2.4;
  return {
    name: 'crouch',
    duration: D,
    loop: true,
    sample(t, c) {
      const p = (TAU * t) / D;
      const br = Math.sin(p);
      c.move('hips', -d.legLen * 0.05, -d.legLen * (0.34 + 0.006 * br));
      lean(c, deg(30) - deg(1.5) * br);
      placeFoot(c, 'l', { x: d.B * 0.07 });
      placeFoot(c, 'r', { x: -d.B * 0.05, roll: deg(-6) });
      for (const [s, ph] of [['r', 0], ['l', 0.8]]) {
        c.rot(`upper_arm_${s}`, deg(36) + deg(3) * Math.sin(p + ph));
        c.rot(`forearm_${s}`, deg(30) + deg(3) * Math.sin(p + ph + 0.5));
      }
      levelHead(c, deg(4) + deg(1.5) * Math.sin(p + 1.5));
    },
  };
}

/** Fighting stance: lead foot forward, knees soft, hands up. */
function stance(c, d, { shift = 0 } = {}) {
  c.move('hips', shift - d.legLen * 0.02, -d.legLen * 0.075);
  placeFoot(c, 'l', { x: d.legLen * 0.19 });
  placeFoot(c, 'r', { x: -d.legLen * 0.17, roll: deg(-6) });
}

function guardTarget(c, side, fwd = 0) {
  const d = c.rig.dims;
  const [sx, sy] = rest(c, `upper_arm_${side}`);
  return [sx + d.upperArm * (0.62 + fwd), sy + d.upperArm * 0.15];
}

function punch(rig) {
  const d = rig.dims;
  const D = 1.0;
  const hit = curve([[0, 0], [0.12, -0.12], [0.24, 1], [0.36, 1], [0.6, 0], [D, 0]]);
  return {
    name: 'punch',
    duration: D,
    loop: true,
    sample(t, c) {
      const h = hit(t);
      const hp = Math.max(0, h);
      stance(c, d, { shift: hp * d.legLen * 0.05 });
      lean(c, deg(6) + deg(10) * hp);
      c.rot('shoulder_r', deg(6) * hp);
      const [gx, gy] = guardTarget(c, 'r', -0.05);
      const [sx, sy] = rest(c, 'upper_arm_r');
      const reach = (d.upperArm + d.forearm) * 1.2;
      c.ik('arm_r', lerp(gx, sx + reach, h), lerp(gy, sy - d.upperArm * 0.02, h));
      const [lx, ly] = guardTarget(c, 'l', 0.08);
      c.ik('arm_l', lx - hp * d.upperArm * 0.12, ly - hp * d.upperArm * 0.05);
      c.rot('hand_r', deg(-8) * (1 - hp));
      levelHead(c, deg(-4));
    },
  };
}

function kick(rig) {
  const d = rig.dims;
  const D = 1.4;
  const hip = rig.skeleton.restHead('thigh_r');
  const kx = curve([[0, 0], [0.28, 0.32], [0.44, 1.15], [0.56, 1.15], [0.74, 0.32], [1.0, 0], [D, 0]]);
  const ky = curve([[0, 0], [0.28, 1], [0.44, 0.95], [0.56, 0.95], [0.74, 1], [1.0, 0], [D, 0]]);
  const up = curve([[0, 0], [0.12, 0.6], [0.28, 1], [0.74, 1], [0.9, 0.6], [1.0, 0], [D, 0]]);
  const footRoll = curveDeg([[0, 0], [0.28, -25], [0.44, 28], [0.56, 28], [0.74, -25], [1.0, 0], [D, 0]]);
  const leanC = curveDeg([[0, 0], [0.28, -4], [0.44, -16], [0.56, -16], [0.74, -4], [1.0, 0], [D, 0]]);
  return {
    name: 'kick',
    duration: D,
    loop: true,
    sample(t, c) {
      const u = up(t);
      c.move('hips', -d.legLen * 0.06 * u, -d.legLen * 0.05 * u);
      lean(c, leanC(t));
      placeFoot(c, 'l', { x: d.legLen * 0.02 });
      // kicking leg: blend from a planted foot into an airborne target
      const ground = footPlacement(rig, 'r', -d.legLen * 0.02 * (1 - u), 0, 0);
      const air = [hip[0] + kx(t) * d.legLen * 0.75, hip[1] - d.legLen * (1 - ky(t) * 0.58) + d.ankleH * 0.2];
      const w = smoothstep(0, 0.6, u);
      c.ik('leg_r', lerp(ground.x, air[0], w), lerp(ground.y, air[1], w));
      c.orient('foot_r', rig.feet.r.footAngle + footRoll(t));
      c.orient('toe_r', rig.feet.r.toeAngle + footRoll(t) + deg(18) * w);
      c.rot('upper_arm_r', deg(30) - deg(55) * smoothstep(0.2, 0.44, t) * (1 - smoothstep(0.56, 0.9, t)));
      c.rot('forearm_r', deg(85));
      c.rot('upper_arm_l', deg(40) + deg(20) * u);
      c.rot('forearm_l', deg(80));
      levelHead(c, -leanC(t) * 0.5);
    },
  };
}

function wave(rig) {
  const d = rig.dims;
  const D = 1.6;
  return {
    name: 'wave',
    duration: D,
    loop: true,
    sample(t, c) {
      const p = (TAU * t) / D;
      c.move('hips', 0, -d.B * 0.008);
      lean(c, deg(-2) + deg(1) * Math.sin(p));
      placeFoot(c, 'l', { x: d.B * 0.05 });
      placeFoot(c, 'r', { x: -d.B * 0.035 });
      c.rot('shoulder_r', deg(10));
      c.rot('upper_arm_r', deg(104));
      c.rot('forearm_r', deg(56) + deg(24) * Math.sin(2 * p));
      c.rot('hand_r', deg(12) * Math.sin(2 * p - 0.6));
      c.rot('upper_arm_l', deg(3) * Math.sin(p));
      c.rot('forearm_l', deg(6));
      levelHead(c, deg(6) + deg(2) * Math.sin(2 * p));
    },
  };
}

export function sideClips(rig) {
  return [restClip(), idle(rig), walk(rig), run(rig), jump(rig), crouchClip(rig), punch(rig), kick(rig), wave(rig)];
}
