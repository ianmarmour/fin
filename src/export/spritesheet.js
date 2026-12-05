// Sprite sheets: one row per clip, one column per frame, all cells sharing
// the same scale and ground line so frames can be swapped without jitter.
// Needs a Canvas 2D context (browser, OffscreenCanvas or a canvas polyfill).

import { Pose, Controls } from '../skeleton.js';
import { Character } from '../character.js';
import { drawCharacter } from '../render.js';

/**
 * @param {Character} character
 * @param {{ clips?: string[], frames?: number, cell?: number, pad?: number, style?: string, colors?: object,
 *           lineWidth?: number, createCanvas?: (w: number, h: number) => HTMLCanvasElement|OffscreenCanvas }} options
 * @returns {{ canvas, atlas }}
 */
export function renderSpriteSheet(character, options = {}) {
  const clips = (options.clips || character.clipNames.filter((c) => c !== 'rest')).map((c) => character.clip(c));
  const frames = Math.max(1, options.frames ?? 12);
  const cell = options.cell ?? 192;
  const pad = options.pad ?? 0.06;
  const make =
    options.createCanvas ||
    ((w, h) => {
      if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      return c;
    });

  const pose = new Pose(character.skeleton);
  const controls = new Controls(character);
  const timesFor = (clip) =>
    Array.from({ length: frames }, (_, i) => (clip.loop ? (clip.duration * i) / frames : frames === 1 ? 0 : (clip.duration * i) / (frames - 1)));

  // shared framing over every frame of every clip
  const outlines = clips.map((clip) =>
    timesFor(clip).map((t) => {
      character.evaluate(clip, t, { pose, controls });
      return character.deform(pose).map((o) => Float64Array.from(o));
    }),
  );
  let b = [Infinity, 0, -Infinity, -Infinity];
  for (const row of outlines) {
    for (const f of row) {
      const fb = Character.bounds(f);
      b = [Math.min(b[0], fb[0]), Math.min(b[1], fb[1]), Math.max(b[2], fb[2]), Math.max(b[3], fb[3])];
    }
  }
  const inner = cell * (1 - 2 * pad);
  const scale = inner / Math.max(b[2] - b[0], b[3] - b[1]);
  const view = { scale, ox: cell / 2 - ((b[0] + b[2]) / 2) * scale, oy: cell / 2 + ((b[1] + b[3]) / 2) * scale };

  const canvas = make(cell * frames, cell * clips.length);
  const ctx = canvas.getContext('2d');
  clips.forEach((clip, row) => {
    outlines[row].forEach((f, col) => {
      ctx.save();
      ctx.beginPath();
      ctx.rect(col * cell, row * cell, cell, cell);
      ctx.clip();
      drawCharacter(ctx, character, f, {
        view: { scale: view.scale, ox: view.ox + col * cell, oy: view.oy + row * cell },
        style: options.style,
        colors: options.colors,
        lineWidth: options.lineWidth,
      });
      ctx.restore();
    });
  });

  const atlas = {
    format: 'fin-spritesheet',
    version: 1,
    cell: { width: cell, height: cell },
    frames,
    pixelsPerMeter: +scale.toFixed(4),
    // pixel position of the model origin (ground, between the feet) inside every cell
    origin: { x: +view.ox.toFixed(2), y: +view.oy.toFixed(2) },
    clips: clips.map((clip, row) => ({
      name: clip.name,
      row,
      frames,
      loop: !!clip.loop,
      duration: clip.duration,
      fps: +(clip.loop ? frames / clip.duration : (frames - 1) / clip.duration).toFixed(4),
      speed: +(clip.speed || 0).toFixed(4),
      times: timesFor(clip).map((t) => +t.toFixed(4)),
    })),
  };
  return { canvas, atlas };
}
