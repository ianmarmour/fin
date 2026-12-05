// Character: the generated outline meshes, skeleton, IK rig and clips, plus
// helpers to evaluate a clip at a time and deform the outlines.

import { resolveParams } from './params.js';
import { buildBody } from './body.js';
import { Skeleton, Pose, Controls, solvePose } from './skeleton.js';
import { buildPartMesh, skinVertices } from './mesh.js';
import { sideClips } from './clips/side.js';
import { frontClips } from './clips/front.js';

export const VIEWS = ['side', 'front'];

export class Character {
  constructor(body, params, preset, seed) {
    this.view = body.view;
    this.params = params;
    this.preset = preset;
    this.seed = seed;
    this.dims = body.dims;
    this.skeleton = new Skeleton(body.bones);
    this.feet = body.feet;
    this.joints = body.joints;
    this.ik = body.ik.map((c) => ({
      ...c,
      upperIndex: this.skeleton.index(c.upper),
      lowerIndex: this.skeleton.index(c.lower),
    }));
    const built = body.parts.map((p) => buildPartMesh(p, this.skeleton, body.mesh));
    const byName = new Map(built.map((p) => [p.name, p]));
    // parts sorted into draw order (back to front)
    this.parts = body.order.map((name, layer) => ({ ...byName.get(name), layer, shade: body.shade[name] || 0 }));
    const index = new Map(this.parts.map((p, i) => [p.name, i]));
    this.groups = body.groups.map((g) => g.map((name) => index.get(name)));
    this.parts.forEach((p) => {
      p.group = this.groups.findIndex((g) => g.includes(index.get(p.name)));
    });
    this.meshOptions = body.mesh;
    const list = this.view === 'front' ? frontClips(this) : sideClips(this);
    this.clips = new Map(list.map((c) => [c.name, c]));
  }

  get clipNames() {
    return [...this.clips.keys()];
  }

  /** Rest angle of a bone (used by clips). */
  restAngle(name) {
    return this.skeleton.restAngle(name);
  }

  clip(name) {
    const c = typeof name === 'string' ? this.clips.get(name) : name;
    if (!c) throw new Error(`unknown clip: ${name}`);
    return c;
  }

  /** Wrap or clamp a time into a clip's range. */
  clipTime(clip, t) {
    const c = this.clip(clip);
    if (c.loop) return ((t % c.duration) + c.duration) % c.duration;
    return Math.min(Math.max(t, 0), c.duration);
  }

  /**
   * Evaluate a clip at time t into a solved pose.
   * `extra(controls)` may add overrides (e.g. interactive IK drags) after the clip.
   */
  evaluate(clip, t = 0, { pose, controls, extra } = {}) {
    const c = this.clip(clip);
    const ctl = controls || new Controls(this);
    ctl.reset();
    c.sample(this.clipTime(c, t), ctl);
    if (extra) extra(ctl);
    return solvePose(this, ctl, pose || new Pose(this.skeleton));
  }

  restPose() {
    return new Pose(this.skeleton);
  }

  /**
   * Deform every part for a pose. Returns one Float64Array of xy positions per
   * part (draw order). With `all` false only outline vertices are skinned.
   */
  deform(pose, { all = false, out } = {}) {
    const skin = pose.skinMatrices();
    return this.parts.map((part, i) => {
      const count = all ? part.vertices.length / 2 : part.outlineCount;
      const buf = out?.[i] && out[i].length >= count * 2 ? out[i] : new Float64Array(count * 2);
      return skinVertices(part, skin, buf, count);
    });
  }

  /** Bounds [minX, minY, maxX, maxY] of deformed outlines. */
  static bounds(outlines) {
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (const o of outlines) {
      for (let i = 0; i < o.length; i += 2) {
        if (o[i] < x0) x0 = o[i];
        if (o[i] > x1) x1 = o[i];
        if (o[i + 1] < y0) y0 = o[i + 1];
        if (o[i + 1] > y1) y1 = o[i + 1];
      }
    }
    return [x0, y0, x1, y1];
  }

  /** Bounds over a whole clip (sampled), handy for framing sprite sheets. */
  clipBounds(clip, samples = 24) {
    const c = this.clip(clip);
    let b = [Infinity, Infinity, -Infinity, -Infinity];
    const pose = new Pose(this.skeleton);
    const controls = new Controls(this);
    for (let i = 0; i <= samples; i++) {
      const t = (c.duration * i) / samples;
      this.evaluate(c, t, { pose, controls });
      const f = Character.bounds(this.deform(pose));
      b = [Math.min(b[0], f[0]), Math.min(b[1], f[1]), Math.max(b[2], f[2]), Math.max(b[3], f[3])];
    }
    return b;
  }
}

/**
 * Generate a rigged, animated humanoid.
 * @param {{ preset?: string, seed?: number|string, view?: 'side'|'front', params?: object }} options
 */
export function createCharacter(options = {}) {
  const { preset, params } = resolveParams(options);
  const body = buildBody(params, options.view);
  return new Character(body, params, preset, options.seed ?? null);
}
