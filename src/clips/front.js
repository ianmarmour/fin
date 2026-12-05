// Animation clips for the front view. The character faces the camera; its
// left side is +x. For the left arm, raising it outward is a positive
// rotation; for the right arm it is negative (mirror images).

import { deg, TAU, curve, placeFoot, levelHead } from './common.js';

const SIDES = [
  ['l', 1],
  ['r', -1],
];

function restClip() {
  return { name: 'rest', duration: 1, loop: true, sample() {} };
}

function idle(rig) {
  const d = rig.dims;
  const D = 3.4;
  return {
    name: 'idle',
    duration: D,
    loop: true,
    sample(t, c) {
      const p = (TAU * t) / D;
      const sway = Math.sin(p);
      c.move('hips', d.B * 0.008 * sway, -d.B * 0.004 - d.B * 0.002 * Math.cos(2 * p));
      c.rot('hips', deg(-1.2) * sway);
      c.rot('spine', deg(1.4) * sway);
      c.rot('chest', deg(0.4) * sway);
      for (const [side, s] of SIDES) {
        c.move(`shoulder_${side}`, 0, d.B * 0.002 * Math.sin(2 * p));
        c.rot(`upper_arm_${side}`, s * deg(2) + deg(2) * Math.sin(p + 0.6));
        c.rot(`forearm_${side}`, s * deg(3) + deg(2) * Math.sin(p + 1.2));
        placeFoot(c, side, {});
      }
      levelHead(c, deg(2) * Math.sin(p + 2));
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
      c.move('hips', -d.B * 0.008, -d.B * 0.004);
      c.rot('hips', deg(1.5));
      c.rot('spine', deg(-2.5) + deg(1) * Math.sin(p));
      c.rot('shoulder_r', deg(-8));
      c.rot('upper_arm_r', deg(-128));
      c.rot('forearm_r', deg(-38) + deg(26) * Math.sin(2 * p));
      c.rot('hand_r', deg(10) * Math.sin(2 * p - 0.7));
      c.rot('upper_arm_l', deg(4) + deg(2) * Math.sin(p));
      c.rot('forearm_l', deg(6));
      for (const [side] of SIDES) placeFoot(c, side, {});
      levelHead(c, deg(-5) + deg(2) * Math.sin(2 * p));
    },
  };
}

function jacks(rig) {
  const d = rig.dims;
  const D = 1.0;
  return {
    name: 'jumping_jacks',
    duration: D,
    loop: true,
    sample(t, c) {
      const ph = (t / D) % 1;
      const open = 0.5 - 0.5 * Math.cos(TAU * ph);
      const hop = Math.abs(Math.sin(TAU * ph));
      const air = d.legLen * 0.07 * hop;
      const dip = d.legLen * 0.05 * Math.pow(1 - hop, 4);
      c.move('hips', 0, air - dip - d.legLen * 0.02 * open);
      for (const [side, s] of SIDES) {
        c.rot(`shoulder_${side}`, s * deg(14) * open);
        c.rot(`upper_arm_${side}`, s * deg(146) * open);
        c.rot(`forearm_${side}`, s * deg(12) * open);
        c.rot(`hand_${side}`, s * deg(10) * open);
        placeFoot(c, side, { x: s * d.legLen * 0.17 * open, lift: air });
      }
      levelHead(c);
    },
  };
}

function cheer(rig) {
  const d = rig.dims;
  const D = 0.9;
  const bounce = curve([[0, 0], [0.22, 1], [0.45, 0], [0.67, 1], [D, 0]], { period: D });
  return {
    name: 'cheer',
    duration: D,
    loop: true,
    sample(t, c) {
      const p = (TAU * t) / D;
      const b = bounce(t);
      c.move('hips', 0, -d.legLen * 0.06 * b);
      c.rot('spine', deg(2) * Math.sin(p));
      for (const [side, s] of SIDES) {
        c.rot(`shoulder_${side}`, s * deg(10));
        c.rot(`upper_arm_${side}`, s * (deg(128) + deg(12) * Math.sin(2 * p)));
        c.rot(`forearm_${side}`, s * (deg(-14) + deg(10) * Math.sin(2 * p + 0.8)));
        c.rot(`hand_${side}`, s * deg(-10));
        placeFoot(c, side, { x: s * d.B * 0.02 });
      }
      levelHead(c, deg(4) * Math.sin(p));
    },
  };
}

/** Marching in place. Knee lifts toward the camera are faked by foreshortening the thigh. */
function march(rig) {
  const D = 1.1;
  return {
    name: 'march',
    duration: D,
    loop: true,
    sample(t, c) {
      const p = (TAU * t) / D;
      c.rot('spine', deg(2) * Math.sin(p));
      c.rot('chest', deg(1) * Math.sin(p));
      for (const [side, s] of SIDES) {
        const q = side === 'r' ? p : p + Math.PI;
        const lift = Math.max(0, Math.sin(q));
        const knee = deg(62) * Math.pow(lift, 1.4);
        const k = Math.cos(knee);
        c.scale(`thigh_${side}`, k, 1);
        c.scale(`shin_${side}`, 1 / k, 1);
        c.rot(`thigh_${side}`, s * deg(2) * lift);
        // arms swing toward/away from the camera: foreshorten the upper arm
        const swing = -Math.sin(q);
        const a = deg(38) * swing;
        const ka = Math.cos(a);
        c.scale(`upper_arm_${side}`, ka, 1);
        c.scale(`forearm_${side}`, 1 / ka, 1);
        c.rot(`upper_arm_${side}`, s * deg(4));
        c.rot(`forearm_${side}`, s * (deg(8) + deg(14) * Math.max(0, swing)));
      }
      levelHead(c, deg(1.5) * Math.sin(p));
    },
  };
}

export function frontClips(rig) {
  return [restClip(), idle(rig), wave(rig), jacks(rig), cheer(rig), march(rig)];
}
