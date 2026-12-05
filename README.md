# fin

Draws humanoid outlines, rigs them and animates them.

Give it a body description (a preset, a seed, or individual sliders) and fin
builds a 2D figure from scratch:

1. **Outline.** Each body part is a smooth union of signed-distance shapes
   (round cones for limbs, ellipses for the head and torso). The outline is
   traced with marching squares and resampled evenly. The soles are cut flat
   so the figure stands on the ground.
2. **Mesh.** The inside of every outline is filled with a conforming Delaunay
   triangulation. The mesh matches the outline exactly.
3. **Rig.** A 22-bone skeleton (pelvis, spine, chest, neck, head, arms, hands,
   legs, feet, toes) with two-bone IK chains for the arms and legs.
4. **Skin weights.** Each shape belongs to a bone. A vertex is weighted by how
   far inside each shape it sits, so the weights blend where the shapes blend.
   Each vertex gets up to 4 influences, with linear blend skinning.
5. **Animation.** The clips are procedural and run through FK and IK:
   - Side view: walk, run, jump, crouch, punch, kick, wave and idle. Feet stay
     planted during stance, with heel-strike and toe-roll.
   - Front view: idle, wave, jumping jacks, cheer and march.

Nothing is drawn by hand, and every figure, including random ones, gets the
whole pipeline. There are no dependencies: plain ES modules that run in Node 18+
and in the browser.

## Editor

```bash
npm start
```

Then open <http://localhost:5173/>. In the editor you can:

- Choose a preset or type a seed. **New figure** (or the R key) makes a random figure.
- Change any of the 17 body parameters; the figure rebuilds as you drag.
- Play any clip. Clips crossfade when you switch, and you can scrub or change speed.
  Space plays or pauses, and the arrow keys step one frame.
- Drag the orange handles to pin a hand, a foot, the hips or the head with IK.
  The clip keeps playing underneath.
- Show the skeleton, onion skins, ground ticks, the triangle mesh or the skin weights.
- Export a PNG frame, an animated SVG, glTF (.glb), rig JSON or a sprite
  sheet with an atlas, or **Export all** as one zip.

## Command line

```bash
npm run rig -- --preset heroic --seed 7
```

```bash
node cli/fin-rig.js -p chibi -v side -f anim -c walk,run -o out/chibi
```

```bash
node cli/fin-rig.js --lineup 8 --seed crowd -f svg
```

`node cli/fin-rig.js --help` lists every option, and `--list` prints the
presets, parameter ranges and clips. Files go to `./out` by default.
`--lineup <n>` also writes `lineup.svg`. The formats are:

| format | file | what it is |
| --- | --- | --- |
| `svg` | `figure-<view>.svg` | the rest pose |
| `anim` | `figure-<view>-<clip>.svg` | one looping SMIL animation per clip; plays in any browser, even inside `<img>` |
| `glb` | `figure-<view>.glb` | glTF 2.0 skinned mesh with one animation per clip (validated with the Khronos glTF validator) |
| `gltf` | `figure-<view>.gltf` | the same as a single JSON file with an embedded buffer |
| `json` | `figure-<view>.rig.json` | the fin-rig format (see below) |

## Library

```js
import { createCharacter, svgAnimation, exportGLB, rigJSON } from './src/index.js';

const hero = createCharacter({ preset: 'heroic', seed: 7, view: 'side' });
hero.clipNames;                          // ['rest', 'idle', 'walk', 'run', ...]

const pose = hero.evaluate('walk', 0.25);   // solved pose at t = 0.25 s
const outlines = hero.deform(pose);         // one Float64Array [x0, y0, x1, y1, ...] per part

// override clip output, e.g. pin the right hand with IK
hero.evaluate('walk', 0.25, { extra: (c) => c.ik('arm_r', 0.3, 1.4) });

const svg = svgAnimation(hero, 'run', { width: 512, height: 512 });
const glb = exportGLB(hero, { fps: 30 });   // Uint8Array
const rig = rigJSON(hero);                  // plain object, JSON.stringify it
```

`createCharacter` accepts `{ preset, seed, view: 'side' | 'front', params }`.
`params` overrides individual parameters, for example `{ headsTall: 3, build: 1.4 }`.
Units are meters, with +y up and the origin on the ground between the feet.

Other exports:

- `Skeleton`, `Pose`, `Controls`, `solvePose` and `solveTwoBone` for the rig itself.
- `svgFrame` and `svgLineup` for still SVGs.
- `buildGLTF`, `toGLB` and `parseGLB` for glTF.
- `bakeClip` samples a clip at a fixed rate.
- `renderSpriteSheet` (in `src/export/spritesheet.js`) needs a Canvas 2D context.
- `src/render.js` draws characters, skeletons, meshes, weights and handles to a canvas.

### fin-rig JSON

Everything another engine needs to play a figure back with nothing but forward
kinematics and linear blend skinning:

- `bones`: name, parent, rest local transform `x, y, rotation`, and length.
  A local transform is `translate(x, y) · rotate(rotation) · scale(scaleX, scaleY)`.
- `parts`: drawn back to front. Each has `vertices` (xy pairs, the first
  `outlineCount` form the outline loop), `triangles`, and 4 `joints` and
  4 `weights` per vertex. Parts in the same `group` share one outline.
- `animations`: per clip, `duration`, `loop`, ground `speed` (m/s) and per-bone
  tracks of absolute local values sampled at `fps`. Only channels that change
  are stored.
- `ik`: the two-bone chains with their bend direction, for runtime posing.

The sprite-sheet atlas (`fin-spritesheet`) gives the cell size, pixels per
meter, the model origin inside each cell, and one row per clip with its frame
times.

## Tests

```bash
npm test
```

The tests cover:

- Geometry: contour accuracy and that the triangulation fills the outline exactly.
- IK: targets are reached, joints bend the right way, and unreachable targets are clamped.
- Every preset in both views: the mesh is sound, weights sum to one, and the rest pose skins to itself.
- Seeded figures are deterministic.
- Every clip: no NaNs, loops close, feet barely go below the ground, and stance feet don't slide.
- Exports: a glTF viewer's skinning matches the rig, rig JSON replays by itself,
  and the SVG and zip files are well formed.

## Layout

```
src/            library (math, sdf, geometry, triangulate, skeleton, params, body, mesh,
                character, style, render, clips/, export/)
app/, index.html  browser editor
cli/fin-rig.js  command line exporter
scripts/serve.js  static server for the editor
test/           node:test suite
```
