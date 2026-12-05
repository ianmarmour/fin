# Judge brief

You are an independent reviewer. Score honestly; you are not being asked to
approve anything. A low score with specific defects is more useful than a
generous one. Nobody has told you what the answer should be.

## What was asked for
A system that turns a 2D drawing of a stylised humanoid into a 3D model built
from primitive building blocks, with pivot points/joints (neck, shoulders,
hips, knees, ankles ...) so it can be animated, at a quality "ready to use in
a production video game", shown as a basic rotating render.

## What to review (all under /home/user/fin)
- Reference drawing (front view): `characters/hooded_mage_sheet/front.webp`.
  The requester also supplied side and back drawings that are NOT available
  as files. In words: from the side the hood rim slants (top forward, bottom
  back), the face shows in profile ahead of the rim, the hood's point flops
  backward and down as a rounded lobe, a thick scarf roll rings the neck with
  a round brooch at the front, the cape hangs as a cone with a gold front
  edge and hem band, and the legs are short boots with a small toe. From the
  back: plain hood, scarf, cape with a gold hem band, two legs.
- Review images: `out/judge/` - `reference_vs_front.png` (drawing, model
  in orthographic front view at the same scale), `likeness_diff.png`,
  `turnaround.png` (front, 3/4, side, back, 3/4 back), `orthographic.png`
  (front, right, back, left), `high_low.png`, `wireframe.png`, and clip
  frames `walk_q/side/back.png`, `walk_low.png` (from below the hem),
  `idle_q/back.png` (includes a head turn), `cast_q/side/back.png`.
- Video: `out/HoodedMageSheet/turntable.mp4` (extract frames with ffmpeg if
  you want more).
- Asset: `out/HoodedMageSheet/HoodedMageSheet.glb`, `.blend`, `report.json`,
  `HoodedMageSheet.physics.json`, `HoodedMageSheet_LOD1.glb`.
- Code: `blockout/`, spec `characters/hooded_mage_sheet/character.json`,
  `README.md`, `tests/`.
- After seeing earlier renders the requester gave art direction that
  departs from the drawing: the face ("mask") should be almond shaped and a
  bit wider, sitting as a head under the hood rather than filling it, and
  the hood a bit less tall and wider, "like it's draping". They also said a
  second character is not wanted; judge the mage.
You may run anything read-only: python (numpy, bpy, PIL are installed), the
tests, your own renders or mesh/rig inspections written to a temp folder.
Do NOT modify files under /home/user/fin.

## Rubric (score each 0-10, then one overall 0-10, one decimal)
1. Likeness - does the model read as the drawn character from the front, and
   plausibly from other angles (shapes, proportions, colours, line work)?
2. Form - quality of the 3D shapes: silhouettes from every angle, no
   intersections/poke-through/holes, clean surfaces and shading.
3. Topology and technical soundness - triangle budget, edge loops, manifold
   parts, normals, materials, glTF validity, scale/orientation.
4. Rig and deformation - skeleton completeness and naming, pivot placement,
   skin weights, how the walk frames deform, cloth handling.
5. System quality - is this a reusable pipeline (code clarity, spec design,
   tests, docs, honesty about limits) rather than a one-off?
Overall: your judgement of fitness for "use in a production video game",
not an average. 9+ means you would ship it with at most cosmetic notes.

## Output format (exactly)
SCORES: likeness=X form=X topology=X rig=X system=X OVERALL=X
DEFECTS: numbered list, most damaging first; each with where you saw it
(file/frame/bone) and what would fix it.
VERIFIED: what you checked yourself (commands/inspections) vs took on trust.
