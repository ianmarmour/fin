// Bake clips (procedural, IK driven) into plain per-bone local transform samples.

import { Pose, Controls } from '../skeleton.js';

const STRIDE = Pose.STRIDE; // rot, x, y, sx, sy

/**
 * Sample a clip at a fixed rate. Returns
 *   { name, duration, loop, speed, frames, times: Float64Array, local: Float64Array }
 * where local holds (frames + 1) * boneCount * 5 values [rot, x, y, sx, sy]
 * (absolute local transforms, rotations unwrapped so they never jump by 2π).
 * Looping clips end on a copy of their first frame.
 */
export function bakeClip(character, clipName, fps = 30) {
  const clip = character.clip(clipName);
  const n = character.skeleton.bones.length;
  const frames = Math.max(1, Math.round(clip.duration * fps));
  const times = new Float64Array(frames + 1);
  const local = new Float64Array((frames + 1) * n * STRIDE);
  const pose = new Pose(character.skeleton);
  const controls = new Controls(character);
  for (let f = 0; f <= frames; f++) {
    const t = (clip.duration * f) / frames;
    times[f] = t;
    character.evaluate(clip, clip.loop && f === frames ? 0 : t, { pose, controls });
    local.set(pose.local, f * n * STRIDE);
    if (f > 0) {
      for (let b = 0; b < n; b++) {
        const o = (f * n + b) * STRIDE;
        const prev = local[o - n * STRIDE];
        while (local[o] - prev > Math.PI) local[o] -= 2 * Math.PI;
        while (local[o] - prev < -Math.PI) local[o] += 2 * Math.PI;
      }
    }
  }
  return { name: clip.name, duration: clip.duration, loop: !!clip.loop, speed: clip.speed || 0, frames, times, local };
}

/** Which channels of a baked clip differ from the rest pose (per bone). */
export function animatedChannels(character, baked, eps = 1e-6) {
  const { bones } = character.skeleton;
  const n = bones.length;
  const out = bones.map(() => ({ rotation: false, translation: false, scale: false }));
  for (let f = 0; f <= baked.frames; f++) {
    for (let b = 0; b < n; b++) {
      const o = (f * n + b) * STRIDE;
      const L = baked.local;
      const bone = bones[b];
      if (Math.abs(L[o] - bone.rotation) > eps) out[b].rotation = true;
      if (Math.abs(L[o + 1] - bone.x) > eps || Math.abs(L[o + 2] - bone.y) > eps) out[b].translation = true;
      if (Math.abs(L[o + 3] - 1) > eps || Math.abs(L[o + 4] - 1) > eps) out[b].scale = true;
    }
  }
  return out;
}
