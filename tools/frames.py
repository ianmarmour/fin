"""Clip frames from three angles:  python tools/frames.py <glb> <out.png> <clip> <frame> [frame ...]"""
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blockout import blender as B  # noqa: E402

glb, out, clip = sys.argv[1:4]
frames = [int(f) for f in sys.argv[4:]]
R = 500
scene, rig, obj, cam = B.open_for_render(glb, res=R, samples=12)
B.set_clip(rig, clip)
B.aim(cam, elev=6)
w = Image.new("RGB", (R * len(frames), R * 3), "white")
tmp = out + ".tmp.png"
for j, yaw in enumerate((-35, -90, 150)):
    for i, f in enumerate(frames):
        B.render_frame(scene, rig, os.path.abspath(tmp), yaw, f)
        w.paste(Image.open(tmp), (R * i, R * j))
os.remove(tmp)
w.save(out)
