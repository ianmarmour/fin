// Bone hierarchy, rest pose, forward kinematics and pose solving (IK + orient constraints).
//
// Each bone has a local frame whose x-axis points along the bone. A bone's
// local transform is T(x, y) * R(rotation) * S(sx, sy) relative to its parent.

import { matTRS, matMul, matInvert, matAngle, wrapAngle, lerp } from './math.js';

export class Skeleton {
  /**
   * @param {Array<{name: string, parent: string|null, head: number[], tail?: number[], rotation?: number, length?: number}>} defs
   *   Bones in parent-before-child order, given by world-space rest head/tail points.
   */
  constructor(defs) {
    this.bones = [];
    this.byName = new Map();
    const worldAngle = [];
    for (const def of defs) {
      const index = this.bones.length;
      const parent = def.parent == null ? -1 : this.index(def.parent);
      const [hx, hy] = def.head;
      let angle = def.rotation ?? 0;
      let length = def.length ?? 0;
      if (def.tail) {
        angle = Math.atan2(def.tail[1] - hy, def.tail[0] - hx);
        length = Math.hypot(def.tail[0] - hx, def.tail[1] - hy);
      }
      let x = hx;
      let y = hy;
      let rotation = angle;
      if (parent >= 0) {
        const pw = this.bones[parent].restWorld;
        const inv = matInvert(pw);
        x = inv[0] * hx + inv[2] * hy + inv[4];
        y = inv[1] * hx + inv[3] * hy + inv[5];
        rotation = angle - worldAngle[parent];
      }
      const local = matTRS(x, y, rotation);
      const restWorld = parent >= 0 ? matMul(this.bones[parent].restWorld, local) : local;
      worldAngle.push(angle);
      const bone = { name: def.name, index, parent, x, y, rotation, length, restWorld, invBind: matInvert(restWorld) };
      this.bones.push(bone);
      this.byName.set(def.name, index);
    }
  }

  index(name) {
    const i = this.byName.get(name);
    if (i === undefined) throw new Error(`unknown bone: ${name}`);
    return i;
  }

  has(name) {
    return this.byName.has(name);
  }

  /** World rest position of a bone's head. */
  restHead(name) {
    const m = this.bones[this.index(name)].restWorld;
    return [m[4], m[5]];
  }

  /** World rest position of a bone's tail. */
  restTail(name) {
    const b = this.bones[this.index(name)];
    const m = b.restWorld;
    return [m[0] * b.length + m[4], m[1] * b.length + m[5]];
  }

  restAngle(name) {
    return matAngle(this.bones[this.index(name)].restWorld);
  }

  /** True if `bone` is `ancestor` or one of its descendants. */
  isDescendant(bone, ancestor) {
    for (let i = bone; i >= 0; i = this.bones[i].parent) if (i === ancestor) return true;
    return false;
  }
}

const STRIDE = 5; // rot, x, y, sx, sy

/** A posed skeleton: absolute local transforms plus derived world matrices. */
export class Pose {
  constructor(skeleton) {
    this.skeleton = skeleton;
    const n = skeleton.bones.length;
    this.local = new Float64Array(n * STRIDE);
    this.world = new Float64Array(n * 6);
    this.reset();
  }

  reset() {
    const { bones } = this.skeleton;
    for (let i = 0; i < bones.length; i++) {
      const b = bones[i];
      const o = i * STRIDE;
      this.local[o] = b.rotation;
      this.local[o + 1] = b.x;
      this.local[o + 2] = b.y;
      this.local[o + 3] = 1;
      this.local[o + 4] = 1;
    }
    this.updateWorld();
    return this;
  }

  copyFrom(other) {
    this.local.set(other.local);
    this.world.set(other.world);
    return this;
  }

  /** Recompute world matrices from local transforms. */
  updateWorld() {
    const { bones } = this.skeleton;
    const L = this.local;
    const W = this.world;
    const m = [0, 0, 0, 0, 0, 0];
    const p = [0, 0, 0, 0, 0, 0];
    for (let i = 0; i < bones.length; i++) {
      const o = i * STRIDE;
      matTRS(L[o + 1], L[o + 2], L[o], L[o + 3], L[o + 4], m);
      const parent = bones[i].parent;
      if (parent >= 0) {
        for (let k = 0; k < 6; k++) p[k] = W[parent * 6 + k];
        matMul(p, m, m);
      }
      for (let k = 0; k < 6; k++) W[i * 6 + k] = m[k];
    }
    return this;
  }

  worldMatrix(i) {
    return Array.from(this.world.subarray(i * 6, i * 6 + 6));
  }

  worldAngle(i) {
    return Math.atan2(this.world[i * 6 + 1], this.world[i * 6]);
  }

  /** World position of a point given in a bone's local frame. */
  point(i, lx = 0, ly = 0) {
    const W = this.world;
    const o = i * 6;
    return [W[o] * lx + W[o + 2] * ly + W[o + 4], W[o + 1] * lx + W[o + 3] * ly + W[o + 5]];
  }

  head(i) {
    return [this.world[i * 6 + 4], this.world[i * 6 + 5]];
  }

  tail(i) {
    return this.point(i, this.skeleton.bones[i].length, 0);
  }

  /** Skinning matrices (world * inverse bind), flat n * 6. */
  skinMatrices(out = new Float64Array(this.skeleton.bones.length * 6)) {
    const { bones } = this.skeleton;
    const w = [0, 0, 0, 0, 0, 0];
    const r = [0, 0, 0, 0, 0, 0];
    for (let i = 0; i < bones.length; i++) {
      for (let k = 0; k < 6; k++) w[k] = this.world[i * 6 + k];
      matMul(w, bones[i].invBind, r);
      out.set(r, i * 6);
    }
    return out;
  }

  /** Linear blend between two poses' local transforms (angles take the short way round). */
  blend(a, b, t) {
    const n = this.local.length;
    for (let o = 0; o < n; o += STRIDE) {
      this.local[o] = a.local[o] + wrapAngle(b.local[o] - a.local[o]) * t;
      for (let k = 1; k < STRIDE; k++) this.local[o + k] = lerp(a.local[o + k], b.local[o + k], t);
    }
    return this.updateWorld();
  }
}

Pose.STRIDE = STRIDE;

/**
 * Animation controls written by clips and solved into a Pose.
 * FK channels are deltas from the rest pose; IK targets and orientations are in model space.
 */
export class Controls {
  constructor(rig) {
    this.rig = rig;
    const n = rig.skeleton.bones.length;
    this.d = new Float64Array(n * STRIDE);
    this.iks = new Map();
    this.orients = new Map();
    this.reset();
  }

  reset() {
    this.d.fill(0);
    for (let o = 0; o < this.d.length; o += STRIDE) {
      this.d[o + 3] = 1;
      this.d[o + 4] = 1;
    }
    this.iks.clear();
    this.orients.clear();
    return this;
  }

  _i(bone) {
    return typeof bone === 'number' ? bone : this.rig.skeleton.index(bone);
  }

  /** Add a local rotation (radians). */
  rot(bone, a) {
    this.d[this._i(bone) * STRIDE] += a;
    return this;
  }

  /** Add a local translation (parent space). */
  move(bone, x, y) {
    const o = this._i(bone) * STRIDE;
    this.d[o + 1] += x;
    this.d[o + 2] += y;
    return this;
  }

  /** Multiply local scale. */
  scale(bone, sx, sy = sx) {
    const o = this._i(bone) * STRIDE;
    this.d[o + 3] *= sx;
    this.d[o + 4] *= sy;
    return this;
  }

  /** Two-bone IK target for a named chain (model space). */
  ik(chain, x, y, mix = 1) {
    this.iks.set(chain, { x, y, mix });
    return this;
  }

  /** Force a bone's world angle (model space), applied after IK. */
  orient(bone, angle, mix = 1) {
    this.orients.set(this._i(bone), { angle, mix });
    return this;
  }
}

/** Analytic two-bone IK in world space. Mutates pose.local for the chain's two bones. */
export function solveTwoBone(pose, upper, lower, tx, ty, bend, mix = 1) {
  const S = STRIDE;
  const [ax, ay] = pose.head(upper);
  const [bx, by] = pose.head(lower);
  const [cx, cy] = pose.tail(lower);
  const la = Math.hypot(bx - ax, by - ay);
  const lb = Math.hypot(cx - bx, cy - by);
  if (la < 1e-9 || lb < 1e-9) return false;
  let dx = tx - ax;
  let dy = ty - ay;
  let d = Math.hypot(dx, dy);
  const reached = d <= la + lb && d >= Math.abs(la - lb);
  const eps = (la + lb) * 1e-5;
  const dc = Math.min(Math.max(d, Math.abs(la - lb) + eps), la + lb - eps);
  if (d < 1e-9) {
    dx = 0;
    dy = -1;
    d = 1;
  }
  const base = Math.atan2(dy, dx);
  const cosA = (la * la + dc * dc - lb * lb) / (2 * la * dc);
  const angA = Math.acos(Math.max(-1, Math.min(1, cosA)));
  const thetaA = base + bend * angA;
  const jx = ax + la * Math.cos(thetaA);
  const jy = ay + la * Math.sin(thetaA);
  // where the effector ends up if the target is unreachable: along the clamped direction
  const ex = ax + (dx / d) * dc;
  const ey = ay + (dy / d) * dc;
  const thetaB = Math.atan2(ey - jy, ex - jx);

  const curA = Math.atan2(by - ay, bx - ax);
  const curB = Math.atan2(cy - by, cx - bx);
  const dA = wrapAngle(thetaA - curA);
  // rotating the upper bone carries the lower one with it
  const dB = wrapAngle(thetaB - (curB + dA));
  pose.local[upper * S] += dA * mix;
  pose.local[lower * S] += dB * mix;
  pose.updateWorld();
  return reached;
}

/** Set a bone's world angle by adjusting its local rotation. */
export function solveOrient(pose, bone, angle, mix = 1) {
  const cur = pose.worldAngle(bone);
  pose.local[bone * STRIDE] += wrapAngle(angle - cur) * mix;
  pose.updateWorld();
}

/**
 * Turn controls into a final pose: rest + FK deltas, then IK chains and
 * orientation constraints in hierarchy order.
 */
export function solvePose(rig, controls, pose = new Pose(rig.skeleton)) {
  const { bones } = rig.skeleton;
  const L = pose.local;
  const D = controls.d;
  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    const o = i * STRIDE;
    L[o] = b.rotation + D[o];
    L[o + 1] = b.x + D[o + 1];
    L[o + 2] = b.y + D[o + 2];
    L[o + 3] = D[o + 3];
    L[o + 4] = D[o + 4];
  }
  pose.updateWorld();

  const steps = [];
  for (const chain of rig.ik) {
    const t = controls.iks.get(chain.name);
    if (t && t.mix > 0) steps.push({ key: chain.upperIndex, chain, t });
  }
  for (const [bone, o] of controls.orients) if (o.mix > 0) steps.push({ key: bone, bone, o });
  steps.sort((a, b) => a.key - b.key);
  for (const s of steps) {
    if (s.chain) solveTwoBone(pose, s.chain.upperIndex, s.chain.lowerIndex, s.t.x, s.t.y, s.chain.bend, s.t.mix);
    else solveOrient(pose, s.bone, s.o.angle, s.o.mix);
  }
  return pose;
}
