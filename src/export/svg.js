// SVG export: a single frame, or an animated (SMIL) loop of a clip.

import { Character } from '../character.js';
import { Pose, Controls } from '../skeleton.js';
import { resolveStyle, drawGroups, defaultLineWidth } from '../style.js';

const fmt = (v, p) => {
  const s = v.toFixed(p);
  return s.includes('.') ? s.replace(/0+$/, '').replace(/\.$/, '') : s;
};

/** Path data for a closed outline, mapped through a model->pixel transform. */
export function pathData(outline, view, precision = 1) {
  const { scale, ox, oy } = view;
  let d = '';
  for (let i = 0; i < outline.length; i += 2) {
    const x = fmt(ox + outline[i] * scale, precision);
    const y = fmt(oy - outline[i + 1] * scale, precision);
    d += (i === 0 ? 'M' : i === 2 ? 'L' : ' ') + x + ' ' + y;
  }
  return d + 'Z';
}

/** Fit model-space bounds into a width x height box with padding (fraction of height). */
export function fitView(bounds, width, height, pad = 0.08) {
  const [x0, y0, x1, y1] = bounds;
  const bw = Math.max(x1 - x0, 1e-6);
  const bh = Math.max(y1 - y0, 1e-6);
  const avail = 1 - 2 * pad;
  const scale = Math.min((width * avail) / bw, (height * avail) / bh);
  const ox = width / 2 - ((x0 + x1) / 2) * scale;
  const oy = height / 2 + ((y0 + y1) / 2) * scale;
  return { scale, ox, oy };
}

function header(width, height, background) {
  const bg = background ? `<rect width="100%" height="100%" fill="${background}"/>` : '';
  return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">${bg}`;
}

function groupsMarkup(character, style, lineWidthPx, ref) {
  let out = '';
  for (const group of drawGroups(character, style)) {
    out += '<g>';
    if (style.stroke) {
      for (const i of group) {
        out += ref(i, `fill="${style.stroke}" stroke="${style.stroke}" stroke-width="${fmt(lineWidthPx * 2, 2)}" stroke-linejoin="round"`);
      }
    }
    for (const i of group) {
      const fill = character.parts[i].shade ? style.far : style.fill;
      out += ref(i, `fill="${fill}"`);
    }
    out += '</g>';
  }
  return out;
}

function groundMarkup(view, width, color) {
  const y = fmt(view.oy, 1);
  return `<line x1="0" y1="${y}" x2="${width}" y2="${y}" stroke="${color}" stroke-width="1"/>`;
}

/**
 * Render one pose (or the rest pose) to an SVG string.
 * options: { width, height, pose, style, colors, lineWidth (model units), background, ground, view }
 */
export function svgFrame(character, options = {}) {
  const { width = 512, height = 512, background = null, ground = false } = options;
  const style = resolveStyle(options.style, options.colors);
  const pose = options.pose || character.restPose();
  const outlines = character.deform(pose);
  const view = options.view || fitView(Character.bounds(outlines), width, height);
  const lw = (options.lineWidth ?? defaultLineWidth(character)) * view.scale;
  const d = outlines.map((o) => pathData(o, view));
  let svg = header(width, height, background);
  if (ground) svg += groundMarkup(view, width, typeof ground === 'string' ? ground : '#9aa0aa');
  svg += groupsMarkup(character, style, lw, (i, attrs) => `<path d="${d[i]}" ${attrs}/>`);
  return svg + '</svg>';
}

/**
 * Animated SVG (SMIL) of a clip. Every part outline keeps a fixed vertex count,
 * so frames interpolate cleanly. Plays in browsers, including inside <img>.
 */
export function svgAnimation(character, clipName, options = {}) {
  const { width = 512, height = 512, fps = 24, background = null, ground = true } = options;
  const clip = character.clip(clipName);
  const style = resolveStyle(options.style, options.colors);
  const frames = Math.max(2, Math.round(clip.duration * fps));
  const pose = new Pose(character.skeleton);
  const controls = new Controls(character);
  const all = [];
  for (let f = 0; f <= frames; f++) {
    const t = clip.loop && f === frames ? 0 : (clip.duration * f) / frames;
    character.evaluate(clip, t, { pose, controls });
    all.push(character.deform(pose).map((o) => Float64Array.from(o)));
  }
  let bounds = [Infinity, Infinity, -Infinity, -Infinity];
  for (const fr of all) {
    const b = Character.bounds(fr);
    bounds = [Math.min(bounds[0], b[0]), Math.min(bounds[1], 0, b[1]), Math.max(bounds[2], b[2]), Math.max(bounds[3], b[3])];
  }
  const view = options.view || fitView(bounds, width, height);
  const lw = (options.lineWidth ?? defaultLineWidth(character)) * view.scale;
  const dur = fmt(clip.duration, 3);
  let svg = header(width, height, background);
  if (ground) svg += groundMarkup(view, width, typeof ground === 'string' ? ground : '#9aa0aa');
  svg += '<defs>';
  character.parts.forEach((part, i) => {
    const values = all.map((fr) => pathData(fr[i], view)).join(';');
    svg += `<path id="p${i}" d="${pathData(all[0][i], view)}"><animate attributeName="d" dur="${dur}s" repeatCount="indefinite" calcMode="linear" values="${values}"/></path>`;
  });
  svg += '</defs>';
  svg += groupsMarkup(character, style, lw, (i, attrs) => `<use href="#p${i}" xlink:href="#p${i}" ${attrs}/>`);
  return svg + '</svg>';
}

/** A row of characters side by side (e.g. random variations), each in its rest or given pose. */
export function svgLineup(characters, options = {}) {
  const { height = 360, gap = 0.18, background = null, ground = true, poses } = options;
  const style = resolveStyle(options.style, options.colors);
  const items = characters.map((ch, k) => {
    const outlines = ch.deform(poses?.[k] || ch.restPose());
    return { ch, outlines, b: Character.bounds(outlines) };
  });
  const maxH = Math.max(...items.map((it) => it.b[3]));
  const scale = (height * 0.86) / maxH;
  let x = 0;
  const placed = items.map((it) => {
    const w = it.b[2] - it.b[0];
    const ox = (x - it.b[0]) * scale;
    x += w + gap;
    return { ...it, view: { scale, ox, oy: height * 0.93 } };
  });
  const width = Math.ceil((x - gap) * scale + height * 0.1);
  const shift = height * 0.05;
  let svg = header(width, height, background);
  if (ground) svg += `<line x1="0" y1="${fmt(height * 0.93, 1)}" x2="${width}" y2="${fmt(height * 0.93, 1)}" stroke="${typeof ground === 'string' ? ground : '#9aa0aa'}" stroke-width="1"/>`;
  for (const it of placed) {
    const view = { ...it.view, ox: it.view.ox + shift };
    const lw = (options.lineWidth ?? defaultLineWidth(it.ch)) * scale;
    const d = it.outlines.map((o) => pathData(o, view));
    svg += groupsMarkup(it.ch, style, lw, (i, attrs) => `<path d="${d[i]}" ${attrs}/>`);
  }
  return svg + '</svg>';
}
