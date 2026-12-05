// fin — procedural humanoid outlines, auto-rigged and animated.
//
//   import { createCharacter, svgAnimation, exportGLB } from './src/index.js';
//   const hero = createCharacter({ preset: 'heroic', seed: 7, view: 'side' });
//   const pose = hero.evaluate('walk', 0.25);

export { createCharacter, Character, VIEWS } from './character.js';
export { PARAM_DEFS, PRESETS, PRESET_NAMES, DEFAULT_PARAMS, randomParams, resolveParams, presetParams } from './params.js';
export { Skeleton, Pose, Controls, solvePose, solveTwoBone } from './skeleton.js';
export { STYLES, STYLE_NAMES, resolveStyle } from './style.js';
export { svgFrame, svgAnimation, svgLineup, fitView, pathData } from './export/svg.js';
export { rigJSON } from './export/rig-json.js';
export { buildGLTF, toGLB, toGLTFJSON, parseGLB } from './export/gltf.js';
export { bakeClip } from './export/bake.js';

import { buildGLTF, toGLB, toGLTFJSON } from './export/gltf.js';

/** Binary glTF (.glb) bytes for a character. */
export const exportGLB = (character, options) => toGLB(buildGLTF(character, options));

/** Self-contained .gltf JSON string for a character. */
export const exportGLTF = (character, options) => toGLTFJSON(buildGLTF(character, options));
