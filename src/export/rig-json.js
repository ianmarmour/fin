// "fin-rig" JSON: everything needed to play the character back in another
// engine with nothing but forward kinematics + linear blend skinning.

import { bakeClip, animatedChannels } from './bake.js';

const round = (v, p) => {
  const k = 10 ** p;
  return Math.round(v * k) / k;
};
const arr = (a, p) => Array.from(a, (v) => round(v, p));

/**
 * @param {import('../character.js').Character} character
 * @param {{ fps?: number, precision?: number, clips?: string[] }} options
 */
export function rigJSON(character, { fps = 30, precision = 5, clips } = {}) {
  const { bones } = character.skeleton;
  const names = bones.map((b) => b.name);
  const p = precision;
  return {
    format: 'fin-rig',
    version: 1,
    generator: 'fin',
    units: 'meters',
    up: '+y',
    view: character.view,
    preset: character.preset,
    seed: character.seed,
    params: Object.fromEntries(Object.entries(character.params).map(([k, v]) => [k, round(v, 4)])),
    notes:
      'Bone local transform = translate(x, y) * rotate(rotation) * scale(scaleX, scaleY), relative to the parent. ' +
      'Skin with linear blend skinning: v\' = sum(w * world(bone) * inverse(restWorld(bone)) * v). ' +
      'Draw parts in array order; parts sharing a group are outlined together.',
    bones: bones.map((b) => ({
      name: b.name,
      parent: b.parent >= 0 ? names[b.parent] : null,
      x: round(b.x, p),
      y: round(b.y, p),
      rotation: round(b.rotation, p),
      length: round(b.length, p),
    })),
    ik: character.ik.map((c) => ({ name: c.name, upper: c.upper, lower: c.lower, bend: c.bend })),
    groups: character.groups.map((g) => g.map((i) => character.parts[i].name)),
    parts: character.parts.map((part) => ({
      name: part.name,
      layer: part.layer,
      group: part.group,
      shade: part.shade,
      outlineCount: part.outlineCount,
      vertices: arr(part.vertices, p),
      triangles: Array.from(part.triangles),
      joints: Array.from(part.joints),
      weights: arr(part.weights, 4),
    })),
    animations: (clips || character.clipNames).map((name) => {
      const baked = bakeClip(character, name, fps);
      const channels = animatedChannels(character, baked);
      const n = bones.length;
      const tracks = {};
      bones.forEach((b, i) => {
        const ch = channels[i];
        if (!ch.rotation && !ch.translation && !ch.scale) return;
        const pick = (k) => Array.from({ length: baked.frames + 1 }, (_, f) => round(baked.local[(f * n + i) * 5 + k], p));
        const t = {};
        if (ch.rotation) t.rotation = pick(0);
        if (ch.translation) {
          t.x = pick(1);
          t.y = pick(2);
        }
        if (ch.scale) {
          t.scaleX = pick(3);
          t.scaleY = pick(4);
        }
        tracks[b.name] = t;
      });
      return {
        name,
        duration: baked.duration,
        loop: baked.loop,
        speed: round(baked.speed, 4),
        fps: round(baked.frames / baked.duration, 4),
        frames: baked.frames + 1,
        tracks,
      };
    }),
  };
}
