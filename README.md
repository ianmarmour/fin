# blockout

Turns a flat 2D drawing of a stylised humanoid into a rigged, animated,
game-ready 3D model, the way an artist blocks a figure out: every body part
is one primitive (ellipsoid, lofted tube, swept ring, lathe, dome, cone
shell), measured from the drawing, with a joint wherever the figure bends.

```
python -m blockout build characters/hooded_mage_sheet     # -> out/HoodedMageSheet/
python -m blockout regions characters/hooded_mage_sheet   # number the shapes in a drawing
python -m pytest tests
```

Output per character (`out/<Name>/`):

| file | what |
| --- | --- |
| `<Name>.glb` | glTF 2.0, metres, +Y up, facing +Z. One skinned mesh + one baked ink-outline mesh, one material, one 8-px-per-swatch palette texture, humanoid skeleton, clips `Walk`, `Idle`, `Cast`. Material is `KHR_materials_unlit`, palette sampled NEAREST with no mip-maps; the painted shading (darker undersides, as in the drawing) is baked into vertex colour (`COLOR_0`), so an engine shows the same picture as the renders here with no custom shader |
| `<Name>.blend` | the same scene for editing |
| `<Name>_LOD1.glb` | the same character from the same measurements with coarser loops and no ink geometry |
| `<Name>.physics.json` | spring-bone chains (cape, hood tip) and body colliders, engine-neutral |
| `report.json` | triangle counts, bones, mesh checks, likeness scores, lowest point per clip |
| `likeness.png` | model's front view next to a diff against the drawing |
| `turntable.mp4/.gif` | rest pose turn, walk turn, idle, cast |
| `regions.png` | what the analyser saw |

## How it works

1. **Read the drawing** (`analyze.py`). Pixels are classified to the palette;
   ink outlines split the colours into regions; outline pixels are shared
   out so neighbouring regions meet mid-stroke. The outer outline is left
   for the model's own ink line.
2. **Register the views** (`views.py`). Front and side drawings share one
   frame: X from the front view's symmetry axis, Y from the ground line to
   the top of the head, Z from the leg axis in the side view. A part's
   width comes from the front, its depth from the side at the same height.
3. **Build each part from a primitive** (`parts.py`, `primitives.py`). A
   spec (`character.json`) lists the parts and which regions each one is
   measured from. Regions are named by a pixel inside them or by a selector
   (`{"material": "navy", "pick": "left"}`).
4. **Rig** (`rig.py`). Unity-Humanoid/VRM bone names; pivots are measured
   (hem, knee, ankle, shoulder...), each joint has edge loops either side,
   skin weights blend smoothly and never exceed four influences. Cloth gets
   its own bone chains.
5. **Ink** (`mesh.py`). Outlines are geometry, so they work in any engine
   with no shader: an inverted hull for silhouettes, thin bands where the
   drawing has a line between two colours, and seam cords where one form
   tucks into another (found from the actual mesh intersection).
6. **Animate and export** (`animations.py`, `blender.py`). Legs are solved
   with two-bone IK so feet stay planted; clips are baked to glTF.
7. **Check** (`likeness.py`, `physics.py`, `tests/`). The model's front view
   is rasterised and compared with the drawing (silhouette IoU, colour
   match); every clip is skinned in numpy to confirm nothing goes through
   the floor and no arm or hand comes through the cape; meshes must be closed, manifold and consistently wound.

## The hooded mage

`characters/hooded_mage_sheet` is the character this was built for.

* 7.4k triangles + 5.2k outline triangles (LOD1: 4.6k, no outline), 49 bones,
  1 material. The cape hangs from eight three-bone chains; the hood's
  lobe from a three-bone chain.
* Art direction from the requester is recorded in the spec as `adjust`
  (face 8 % wider; hood 7 % wider and 7 % lower so it drapes). Without it
  the front view scores IoU 0.98 / colour 0.92 against the drawing (a test
  asserts this); with it, 0.95 / 0.89 by design.
* The face is built "as drawn": an almond that comes to a point under the
  hood's peak, round below the cheeks.

`characters/hooded_mage` builds the same character from the front drawing
alone (depths inferred).  `characters/scout` is a small regression
character with no cape, visible arms and a side view measured from an image
(`draw.py` draws its sheet).

## Limits, stated plainly

* The mage's side and back drawings were never available as files, so its
  side depths in the spec are traced numbers, not measurements. The measured
  path (`"side_profile": {"view": "side", ...}`) is exercised by the scout.
* Part builders exist for: head, eyes, hood, cap, scarf, brooch, cape,
  torso/body, legs, arms. A character needing another kind of part (hair
  locks, tail, weapon) needs a new builder.
* Drawings must be flat-coloured with ink outlines and a transparent
  background, front view symmetric, standing.
* The mage's arms are hidden by the cape in every drawing; they are
  inferred so the humanoid rig is complete, and the cape is weighted to
  drape over them.
* No facial rig, no fingers, one LOD. Cloth is bone-driven; the physics
  file describes spring chains and colliders but simulation is the
  engine's job.
* Clips are procedural demonstrations of the rig, not hand animation. In
  `Cast` is a crouch and a burst that throws the cloak open; the arms lift
  it from underneath and never leave it.
* UVs point at palette swatches. A painted texture would need an unwrap.
* Shading is baked for the rest pose under one fixed key light; it does
  not respond to scene lights (the material is unlit by design).
* Likeness is measured from the front only; there is no side or back
  drawing on disk to measure against.
