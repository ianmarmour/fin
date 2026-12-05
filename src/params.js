// Body parameters, presets and seeded randomisation.

import { createRng, clamp } from './math.js';

/** Parameter schema. Values are multipliers around 1 unless a unit is given. */
export const PARAM_DEFS = [
  { key: 'height', label: 'Height', unit: 'm', min: 0.5, max: 2.5, step: 0.01, value: 1.75, group: 'Proportions' },
  { key: 'headsTall', label: 'Heads tall', min: 2.2, max: 9, step: 0.1, value: 7.4, group: 'Proportions' },
  { key: 'headWidth', label: 'Head width', min: 0.6, max: 1.25, step: 0.01, value: 0.82, group: 'Proportions' },
  { key: 'neck', label: 'Neck length', min: 0.2, max: 2, step: 0.01, value: 1, group: 'Proportions' },
  { key: 'legs', label: 'Leg length', min: 0.7, max: 1.3, step: 0.01, value: 1, group: 'Proportions' },
  { key: 'arms', label: 'Arm length', min: 0.7, max: 1.3, step: 0.01, value: 1, group: 'Proportions' },
  { key: 'shoulders', label: 'Shoulders', min: 0.6, max: 1.6, step: 0.01, value: 1, group: 'Shape' },
  { key: 'chest', label: 'Chest', min: 0.6, max: 1.6, step: 0.01, value: 1, group: 'Shape' },
  { key: 'waist', label: 'Waist', min: 0.6, max: 1.8, step: 0.01, value: 1, group: 'Shape' },
  { key: 'hips', label: 'Hips', min: 0.6, max: 1.6, step: 0.01, value: 1, group: 'Shape' },
  { key: 'build', label: 'Build', min: 0.5, max: 2, step: 0.01, value: 1, group: 'Shape' },
  { key: 'muscle', label: 'Muscle', min: 0.5, max: 1.8, step: 0.01, value: 1, group: 'Shape' },
  { key: 'hands', label: 'Hands', min: 0.5, max: 2, step: 0.01, value: 1, group: 'Shape' },
  { key: 'feet', label: 'Feet', min: 0.5, max: 2, step: 0.01, value: 1, group: 'Shape' },
  { key: 'smooth', label: 'Smoothing', min: 0.2, max: 2.5, step: 0.01, value: 1, group: 'Rig' },
  { key: 'softness', label: 'Joint softness', min: 0.3, max: 3, step: 0.01, value: 1, group: 'Rig' },
  { key: 'detail', label: 'Outline detail', min: 0.5, max: 2, step: 0.01, value: 1, group: 'Rig' },
];

export const DEFAULT_PARAMS = Object.freeze(Object.fromEntries(PARAM_DEFS.map((d) => [d.key, d.value])));

export const PRESETS = {
  average: {},
  heroic: { height: 1.9, headsTall: 8.3, shoulders: 1.3, chest: 1.2, waist: 0.88, hips: 0.95, muscle: 1.45, legs: 1.04, build: 1.05 },
  slender: { height: 1.72, headsTall: 7.8, shoulders: 0.88, chest: 0.85, waist: 0.8, hips: 1.05, build: 0.75, muscle: 0.8, legs: 1.05, neck: 1.15 },
  heavy: { height: 1.78, headsTall: 7.1, build: 1.45, waist: 1.65, chest: 1.2, hips: 1.25, muscle: 1.05, legs: 0.94, neck: 0.65 },
  stocky: { height: 1.35, headsTall: 5.2, shoulders: 1.35, build: 1.4, legs: 0.82, arms: 0.96, hands: 1.3, feet: 1.25, neck: 0.45, muscle: 1.3, waist: 1.2 },
  lanky: { height: 1.98, headsTall: 8.5, legs: 1.14, arms: 1.16, build: 0.68, shoulders: 0.95, neck: 1.35, muscle: 0.75 },
  child: { height: 1.15, headsTall: 5.6, headWidth: 0.86, shoulders: 0.85, build: 0.85, muscle: 0.75, legs: 0.95, hands: 0.9, neck: 0.8 },
  chibi: { height: 1.0, headsTall: 2.7, headWidth: 0.92, neck: 0.4, legs: 0.92, arms: 0.85, build: 1.15, hands: 1.45, feet: 1.4, muscle: 0.8 },
};

export const PRESET_NAMES = Object.keys(PRESETS);

/** Clamp every known parameter into its legal range, filling defaults. */
export function normalizeParams(p = {}) {
  const out = {};
  for (const d of PARAM_DEFS) {
    const v = Number(p[d.key]);
    out[d.key] = Number.isFinite(v) ? clamp(v, d.min, d.max) : d.value;
  }
  return out;
}

/** Parameters for a preset (unknown names fall back to average). */
export function presetParams(name = 'average') {
  return normalizeParams({ ...DEFAULT_PARAMS, ...(PRESETS[name] || {}) });
}

/**
 * Seeded random body. Picks a preset (unless one is given) and jitters every
 * parameter around it, so the same seed always yields the same figure.
 */
export function randomParams(seed, preset) {
  const rng = createRng(seed);
  const gauss = () => (rng() + rng() + rng() - 1.5) / 1.5; // roughly [-1, 1], bell shaped
  let base = preset;
  if (!base || !PRESETS[base]) {
    const weights = { average: 4, heroic: 2, slender: 2, heavy: 2, stocky: 1, lanky: 1.5, child: 1, chibi: 1 };
    const total = Object.values(weights).reduce((a, b) => a + b, 0);
    let r = rng() * total;
    base = 'average';
    for (const [k, w] of Object.entries(weights)) {
      r -= w;
      if (r <= 0) {
        base = k;
        break;
      }
    }
  }
  const p = presetParams(base);
  const spread = { height: 0.07, headsTall: 0.06, smooth: 0, softness: 0, detail: 0 };
  for (const d of PARAM_DEFS) {
    const s = spread[d.key] ?? 0.11;
    if (!s) continue;
    p[d.key] = clamp(p[d.key] * (1 + gauss() * s), d.min, d.max);
  }
  return { preset: base, params: normalizeParams(p) };
}

/**
 * Resolve user options into concrete parameters:
 *   { preset?, seed?, params?: {...overrides} }
 * A seed jitters the preset (or picks a random one); overrides always win.
 */
export function resolveParams(options = {}) {
  let preset = options.preset && PRESETS[options.preset] ? options.preset : undefined;
  let params;
  if (options.seed !== undefined && options.seed !== null && options.seed !== '') {
    const r = randomParams(options.seed, preset);
    preset = r.preset;
    params = r.params;
  } else {
    preset = preset || 'average';
    params = presetParams(preset);
  }
  return { preset, params: normalizeParams({ ...params, ...(options.params || {}) }) };
}
