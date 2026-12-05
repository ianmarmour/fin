"""Quick stills while iterating:  python tools/preview.py <character dir> [clip frame ...]"""
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blockout import blender as B  # noqa: E402
from blockout.build import build  # noqa: E402

ch = build(sys.argv[1])
os.makedirs("out/_preview", exist_ok=True)
glb = B.export_glb(ch, "out/_preview")
R = 640
scene, rig, obj, cam = B.open_for_render(glb, res=R)
if len(sys.argv) > 2:
    clip = sys.argv[2]
    frames = [int(f) for f in sys.argv[3:]]
    views = [(f"{clip}{f}", -35 if i % 2 == 0 else -90, clip, f, None)
             for i, f in enumerate(frames)]
else:
    views = [("front", 0, None, 0, 1.25), ("q", -40, None, 0, None),
             ("side", -90, None, 0, 1.25), ("qb", 140, None, 0, None),
             ("back", 180, None, 0, 1.25)]
w = Image.new("RGB", (R * len(views), R), "white")
for i, (name, yaw, clip, fr, ortho) in enumerate(views):
    B.aim(cam, elev=0 if ortho else 8, ortho=ortho)
    B.set_clip(rig, clip)
    path = os.path.abspath(f"out/_preview/{name}.png")
    B.render_frame(scene, rig, path, yaw, fr)
    w.paste(Image.open(path), (R * i, 0))
w.save("out/_preview/sheet.png")
print("tris", ch.mesh.report()["tris"], "outline", ch.outline.report()["tris"])
