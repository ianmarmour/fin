#!/usr/bin/env node
// Command line front end: generate a rigged humanoid and export it.

import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import {
  createCharacter,
  PRESET_NAMES,
  PARAM_DEFS,
  STYLE_NAMES,
  svgFrame,
  svgAnimation,
  svgLineup,
  rigJSON,
  exportGLB,
  exportGLTF,
} from '../src/index.js';

const HELP = `fin-rig — draw, rig and animate humanoid outlines

Usage: fin-rig [options]

  -p, --preset <name>    ${PRESET_NAMES.join(' | ')} (default: average)
  -s, --seed <seed>      random variation (number or text); omit for the exact preset
  -v, --view <view>      side | front | both (default: both)
      --set k=v,...      override body parameters, e.g. --set headsTall=3,build=1.4
  -o, --out <dir>        output directory (default: ./out)
  -f, --formats <list>   svg,anim,glb,gltf,json (default: svg,anim,glb,json)
  -c, --clips <list>     clips to export (default: all for the view)
      --style <name>     ${STYLE_NAMES.join(' | ')} (default: layered)
      --size <px>        SVG size (default: 512)
      --fps <n>          bake / animation rate (default: 30 for glb/json, 24 for svg)
      --lineup <n>       also write lineup.svg with n seeded variations
      --list             print presets, parameters and clips, then exit
  -h, --help

Examples:
  fin-rig --preset heroic --seed 7
  fin-rig -p chibi -v side -f anim -c walk,run
  fin-rig --lineup 8 --seed crowd -f svg
`;

const { values: args } = parseArgs({
  options: {
    preset: { type: 'string', short: 'p' },
    seed: { type: 'string', short: 's' },
    view: { type: 'string', short: 'v', default: 'both' },
    set: { type: 'string' },
    out: { type: 'string', short: 'o', default: 'out' },
    formats: { type: 'string', short: 'f', default: 'svg,anim,glb,json' },
    clips: { type: 'string', short: 'c' },
    style: { type: 'string', default: 'layered' },
    size: { type: 'string', default: '512' },
    fps: { type: 'string' },
    lineup: { type: 'string' },
    list: { type: 'boolean' },
    help: { type: 'boolean', short: 'h' },
  },
});

if (args.help) {
  process.stdout.write(HELP);
  process.exit(0);
}

const fail = (msg) => {
  process.stderr.write(`fin-rig: ${msg}\n`);
  process.exit(1);
};

if (args.list) {
  console.log('presets:', PRESET_NAMES.join(', '));
  console.log('parameters:');
  for (const d of PARAM_DEFS) console.log(`  ${d.key.padEnd(10)} ${String(d.min).padStart(4)} .. ${String(d.max).padEnd(4)} default ${d.value}`);
  for (const view of ['side', 'front']) console.log(`${view} clips:`, createCharacter({ view }).clipNames.join(', '));
  process.exit(0);
}

if (args.preset && !PRESET_NAMES.includes(args.preset)) fail(`unknown preset "${args.preset}"`);
if (!['side', 'front', 'both'].includes(args.view)) fail(`unknown view "${args.view}"`);
if (!STYLE_NAMES.includes(args.style)) fail(`unknown style "${args.style}"`);

const overrides = {};
if (args.set) {
  for (const kv of args.set.split(',')) {
    const [k, v] = kv.split('=');
    if (!PARAM_DEFS.some((d) => d.key === k)) fail(`unknown parameter "${k}"`);
    if (!Number.isFinite(Number(v))) fail(`parameter ${k} needs a number`);
    overrides[k] = Number(v);
  }
}

const seed = args.seed === undefined ? undefined : /^-?\d+$/.test(args.seed) ? Number(args.seed) : args.seed;
const formats = new Set(args.formats.split(',').map((s) => s.trim()));
const size = Number(args.size) || 512;
const outDir = resolve(args.out);
mkdirSync(outDir, { recursive: true });
const written = [];
const write = (name, data) => {
  writeFileSync(join(outDir, name), data);
  written.push(name);
};

const views = args.view === 'both' ? ['side', 'front'] : [args.view];
for (const view of views) {
  const ch = createCharacter({ preset: args.preset, seed, view, params: overrides });
  const clips = args.clips ? args.clips.split(',').filter((c) => ch.clips.has(c)) : ch.clipNames;
  if (args.clips && !clips.length) fail(`none of the clips exist in the ${view} view (${ch.clipNames.join(', ')})`);
  const base = `figure-${view}`;
  if (formats.has('svg')) write(`${base}.svg`, svgFrame(ch, { width: size, height: size, style: args.style, ground: true }));
  if (formats.has('anim')) {
    for (const c of clips) {
      if (c === 'rest') continue;
      write(`${base}-${c}.svg`, svgAnimation(ch, c, { width: size, height: size, style: args.style, fps: Number(args.fps) || 24 }));
    }
  }
  const fps = Number(args.fps) || 30;
  if (formats.has('json')) write(`${base}.rig.json`, JSON.stringify(rigJSON(ch, { fps, clips })));
  if (formats.has('glb')) write(`${base}.glb`, exportGLB(ch, { fps, clips, style: args.style }));
  if (formats.has('gltf')) write(`${base}.gltf`, exportGLTF(ch, { fps, clips, style: args.style }));
  if (view === views[0]) {
    console.log(`${ch.preset}${seed !== undefined ? ` (seed ${seed})` : ''}: ${ch.skeleton.bones.length} bones, ${ch.parts.length} parts, ${ch.parts.reduce((s, p) => s + p.vertices.length / 2, 0)} vertices`);
  }
}

if (args.lineup) {
  const count = Math.max(1, Math.min(40, Number(args.lineup) || 6));
  const view = views[0];
  const chars = Array.from({ length: count }, (_, i) =>
    createCharacter({ preset: args.preset, seed: `${seed ?? 'lineup'}-${i}`, view, params: overrides }),
  );
  write('lineup.svg', svgLineup(chars, { height: Math.round(size * 0.7), style: args.style }));
}

console.log(`wrote ${written.length} file(s) to ${outDir}:`);
for (const f of written) console.log(`  ${f}`);
