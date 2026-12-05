# blockout

Turns flat-shaded 2D character drawings into rigged, animated, game-ready 3D
models (`.glb` + `.blend`) by blocking the figure out from primitive forms,
the way a character artist does.

```bash
pip install -r requirements.txt
python -m blockout build characters/hooded_mage_sheet   # -> out/HoodedMageSheet/
python -m blockout regions characters/hooded_mage_sheet # number the shapes in a drawing
python -m pytest tests
```

`build` writes the model, a `.blend` with quads intact, `report.json`
(triangle counts, bones, mesh checks), and a turntable video rendered from the
exported `.glb` itself.

## How it works

1. **Read the drawing** (`analyze.py`). Pixels are classified against a small
   palette; the ink outlines split the colour areas into regions (hood, trim,
   face, each cape panel, each leg ...). Outline pixels are shared out so
   neighbouring regions meet mid-stroke.
2. **Layer the views on shared axes** (`views.py`). Everything is put in one
   frame: Y from the ground line to the top of the head, X from the front
   view's symmetry axis, Z from the leg axis in the side view. A part's width
   comes from the front view and its depth from the side view at the same
   height. With only a front view, depth falls back to a per-part ratio.
3. **Block it out** (`parts.py`, `primitives.py`). Each part is one primitive
   fitted to its regions:

   | part | primitive | measured from the drawing |
   |---|---|---|
   | head | ellipsoid | ellipse fitted to the un-occluded edge of the face |
   | eyes | surface decals | eye regions, projected onto the head |
   | hood | inflated silhouette | outline, trim band and face opening traced round the head; depth along the side-view centre line |
   | hood tip | swept tube | spine and thickness from the side view |
   | scarf | swept ring | lobe height and thickness |
   | brooch | flattened ellipsoids | circle fit |
   | cape | cone shell with thickness | side silhouette, front opening, trim width, hem line |
   | tunic, legs | lofted tubes | row-by-row widths (and depths) |
   | arms | lofted tubes | *inferred* - hidden under the cape |

   Primitives are quad grids with edge loops round the form and extra loops
   either side of each joint. Drawn ink lines between trim and cloth become
   thin bands of geometry, and an inverted-hull outline mesh is baked in, so
   the look survives in any engine without a custom shader.
4. **Rig** (`rig.py`). Parts place their own joints. Bones use Unity Humanoid /
   VRM names (Hips, Spine, Chest, Neck, Head, shoulders, arms, legs, feet),
   plus hood-tip bones and eight two-bone cape chains for spring-bone physics.
   Weights are smooth across joints, at most 4 influences, normalised.
5. **Export and render** (`blender.py`). Blender (as a Python module) builds
   the armature, exports glTF 2.0 (+Y up, facing +Z, metres) with a `Walk`
   clip, then re-imports that file for the toon-shaded turntable.

## Adding a character

Make `characters/<name>/` with the image(s) and a `character.json`: the
palette, then one entry per part giving its type, the seed pixel of each
region it is measured from (`regions` prints them), and its depth source.
See `characters/hooded_mage` (front view only) and
`characters/hooded_mage_sheet` (front + side).

## Known limits

- Deciding which regions make up which part is authored in the spec, not
  detected.
- `hooded_mage_sheet` takes its side profiles from hand-traced numbers,
  because only the front image was available as a file. Put the side view in
  the folder and replace a traced profile with
  `{"view": "side", "regions": [[x, y], ...]}` to measure it instead (hood
  rim/crown curves are trace-only for now).
- The back view is not used; the back mirrors what front and side imply.
- Flat colours are separate materials (8 draw calls with the outline). Merge
  to a palette texture if draw calls matter.
- The rest pose has the arms down under the cape, not a T-pose.
