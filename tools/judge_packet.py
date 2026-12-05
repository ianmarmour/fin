"""Render a fixed set of review images for a built character.

python tools/judge_packet.py out/HoodedMageSheet/HoodedMageSheet.glb \
    characters/hooded_mage_sheet/front.webp out/judge
"""
import math
import os
import sys

import bpy
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blockout import blender as B  # noqa: E402

glb, ref, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
R = 900
scene, rig, obj, cam = B.open_for_render(glb, res=R, samples=16)


def shot(name, yaw, elev=0.0, clip=None, frame=0):
    B.aim(cam, elev=elev)
    B.set_clip(rig, clip)
    path = os.path.abspath(os.path.join(out, name + ".png"))
    B.render_frame(scene, rig, path, yaw, frame)
    return path


def strip(name, paths):
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = Image.new("RGB", (sum(i.width for i in ims), ims[0].height), "white")
    x = 0
    for i in ims:
        w.paste(i, (x, 0))
        x += i.width
    w.save(os.path.join(out, name + ".png"))


views = [shot("front", 0), shot("three_quarter", -40, 8), shot("side", -90),
         shot("back", 180), shot("three_quarter_back", 140, 8),
         shot("top_down", -30, 40), shot("low", -30, -20)]
strip("turnaround", views[:5])
walk = [shot(f"walk_{f:02d}", -35 if i % 2 == 0 else -90, 6, "Walk", f)
        for i, f in enumerate((0, 3, 6, 9, 12, 15, 18, 21))]
strip("walk_frames", walk)

# reference next to the front render, both cropped to the figure
r = Image.open(ref).convert("RGBA")
bg = Image.new("RGBA", r.size, "white")
bg.alpha_composite(r)
r = bg.convert("RGB").resize((R, R))
strip("reference_vs_front", [os.path.join(out, "_ref.png") if r.save(
    os.path.join(out, "_ref.png")) else os.path.join(out, "_ref.png"),
    views[0]])

# wireframe of the shipped (triangulated) mesh
B.set_clip(rig, None)
for o in scene.objects:
    if o.type == "MESH" and o.name.endswith("_Outline"):
        o.hide_render = True
wf = obj.modifiers.new("Wire", "WIREFRAME")
wf.thickness = 0.0025
wf.use_replace = False
wf.material_offset = len(obj.data.materials)
m = bpy.data.materials.new("wire")
m.use_nodes = True
nt = m.node_tree
nt.nodes.clear()
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Color"].default_value = (0, 0, 0, 1)
o_ = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(em.outputs[0], o_.inputs[0])
obj.data.materials.append(m)
strip("wireframe", [shot("wire_front", 0), shot("wire_q", -40, 8),
                    shot("wire_side", -90), shot("wire_back", 180)])
