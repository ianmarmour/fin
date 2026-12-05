"""Close-up stills of the cloth junctions:  python tools/closeup.py <glb> <out.png> [clip frame]"""
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blockout import blender as B  # noqa: E402

glb, out = sys.argv[1:3]
clip = sys.argv[3] if len(sys.argv) > 3 else None
frame = int(sys.argv[4]) if len(sys.argv) > 4 else 0
R = 800
scene, rig, obj, cam = B.open_for_render(glb, res=R, samples=16)
B.set_clip(rig, clip)
tmp = out + ".tmp.png"
shots = [(0, 5, 0.62), (-45, 10, 0.62), (-90, 5, 0.62), (-135, 10, 0.62),
         (180, 5, 0.62), (-30, 5, 0.25), (150, 5, 0.25), (-30, -25, 0.3)]
w = Image.new("RGB", (R * 4, R * 2), "white")
for i, (yaw, elev, h) in enumerate(shots):
    B.aim(cam, target=(0, 0, h), dist=1.25, elev=elev)
    B.render_frame(scene, rig, os.path.abspath(tmp), yaw, frame)
    w.paste(Image.open(tmp), (R * (i % 4), R * (i // 4)))
os.remove(tmp)
w.save(out)
